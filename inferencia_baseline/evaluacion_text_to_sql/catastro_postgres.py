"""Ejecución de las consultas de Catastro en PostgreSQL con una cuenta de lectura."""
from __future__ import annotations

import secrets

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.tokens import TokenType


# Operaciones SELECT presentes en las referencias y predicciones archivadas.
# La lista también restringe las llamadas a funciones (incluidas las de extensiones).
READ_NODES = frozenset("""
abs alias and anonymous array arraycontainedby boolean bytestring case cast coalesce column
count cte datatype distinct dpipe eq exists filter from gt gte group having identifier if ilike in
is join length like literal lt lte min neq not null or order ordered paren regexpilike regexplike
select star sub subquery substring sum table tablealias trim union upper where with
""".split())


def checked_select(sql, schema, relations):
    """Conserva el SQL original y elimina el delimitador final para usarlo como subconsulta."""
    try:
        tokens = sqlglot.Dialect.get_or_raise("postgres").tokenize(sql)
        delimiters = [i for i, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
        if delimiters:
            if delimiters != [len(tokens) - 1]:
                return "not_single_query", None
            sql = sql[:tokens[-1].start]
        tree = sqlglot.parse_one(sql, read="postgres")
        if not isinstance(tree, (exp.Select, exp.Union)):
            return "not_readonly_query", None
        for node in tree.walk():
            if node.key not in READ_NODES:
                return "unsupported_operation", None
            if isinstance(node, exp.Anonymous) and node.name.upper() != "ALL":
                return "unsupported_function", None
            if isinstance(node, exp.DataType) and node.sql(dialect="postgres") not in {"TEXT", "BIGINT"}:
                return "unsupported_type", None
        for scope in traverse_scope(tree):
            for _, relation in scope.selected_sources.values():
                if isinstance(relation, exp.Table) and (
                    relation.catalog or relation.db not in ("", schema) or relation.name not in relations
                ):
                    return "relation_out_of_scope", None
    except (SqlglotError, RecursionError):
        return "sql_error", None
    return "ok", sql


class PostgresCatastro:
    def __init__(self, catalog, timeout_seconds, max_rows):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("La evaluación en PostgreSQL requiere psycopg 3 (psycopg[binary]).") from exc
        self.driver = psycopg
        self.schema = catalog["pg_schema"]
        self.table_columns = {table["name_original"]: [] for table in catalog["tables"]}
        self.geometry_columns = set()
        for column in catalog["columns"]:
            table, name = column["table_name"], column["name_original"]
            self.table_columns[table].append(name)
            if column["column_type"].split("(")[0].split(".")[-1] in {"geometry", "geography"}:
                self.geometry_columns.add((table, name))
        self.views = set(catalog["views"])
        self.relations = set(self.table_columns) | self.views
        self.spatial_types = set()
        self.timeout_ms = int(timeout_seconds * 1000)
        self.max_rows = max_rows
        self.salt = secrets.token_hex(32)
        self.connection = None

    def connect(self):
        pg = self.driver
        conn = pg.connect(autocommit=True, connect_timeout=10, application_name="evaluacion_catastro",
                          options=f"-c default_transaction_read_only=on -c statement_timeout={self.timeout_ms}")
        try:
            with conn.cursor() as cur:
                cur.execute(pg.sql.SQL("SET search_path TO pg_catalog, {}, pg_temp")
                            .format(pg.sql.Identifier(self.schema)))
                cur.execute("SET extra_float_digits TO 3")
                cur.execute("SELECT n.oid, has_schema_privilege(n.oid, 'USAGE') "
                            "FROM pg_namespace n WHERE n.nspname = %s", (self.schema,))
                found = cur.fetchone()
                if not found or not found[1]:
                    raise ValueError(f"El esquema de Catastro {self.schema} falta o no es accesible.")
                self.check_catalog(cur, found[0])
        except BaseException:
            conn.close()
            raise
        self.connection = conn

    def check_catalog(self, cur, namespace_oid):
        # El formato binario nativo de PostGIS conserva dimensiones, coordenadas y SRID.
        cur.execute("""
            SELECT t.oid
            FROM pg_extension e JOIN pg_depend d ON d.refobjid = e.oid
            JOIN pg_type t ON t.oid = d.objid
            WHERE e.extname = 'postgis' AND d.refclassid = 'pg_extension'::regclass
              AND d.classid = 'pg_type'::regclass AND d.deptype = 'e'
              AND t.typname IN ('geometry', 'geography')
        """)
        self.spatial_types = {oid for (oid,) in cur}
        cur.execute("""
            SELECT c.relname, c.relkind, a.attname, a.atttypid,
                   has_column_privilege(c.oid, a.attnum, 'SELECT')
            FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid
            WHERE c.relnamespace = %s AND c.relname = ANY(%s)
              AND a.attnum > 0 AND NOT a.attisdropped
            ORDER BY c.relname, a.attnum
        """, (namespace_oid, sorted(self.relations)))
        actual = {}
        for table, kind, column, type_oid, readable in cur:
            if kind not in ({"v", "m"} if table in self.views else {"r", "p", "f"}):
                raise ValueError(f"El tipo de relación de {self.schema}.{table} difiere del catálogo.")
            if not readable:
                raise ValueError(f"Se requiere permiso SELECT sobre {self.schema}.{table}.{column}.")
            if (table, column) in self.geometry_columns and type_oid not in self.spatial_types:
                raise ValueError(f"La columna {self.schema}.{table}.{column} requiere el tipo PostGIS del catálogo.")
            actual.setdefault(table, []).append(column)
        missing = self.relations.difference(actual)
        if missing:
            raise ValueError(f"Faltan relaciones del catálogo en {self.schema}: {', '.join(sorted(missing))}.")
        for table, columns in self.table_columns.items():
            if actual[table] != columns:
                raise ValueError(f"Los nombres o el orden de las columnas de {self.schema}.{table} difieren del catálogo.")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.connection.close()

    def run_question(self, evaluate):
        """Referencia y predicciones de una pregunta observan la misma instantánea."""
        for attempt in range(2):
            try:
                with self.connection.transaction():
                    self.connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                    return evaluate(self.execute)
            except self.driver.OperationalError as exc:
                if attempt or not (self.connection.closed or (exc.sqlstate or "").startswith("08")):
                    raise
                self.connection.close()
                self.connect()

    def execute(self, sql):
        status, query = checked_select(sql, self.schema, self.relations)
        if query is None:
            return status, None
        conn = self.connection
        try:
            # El savepoint aísla los errores de una predicción de las demás.
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(f"SELECT * FROM (\n{query}\n) AS q LIMIT 0")
                columns = cur.description
                aliases = [f"v{i}" for i in range(len(columns))]
                fields = []
                for name, column in zip(aliases, columns):
                    if column.type_code in self.spatial_types:
                        name = (f"CASE WHEN {name} IS NOT NULL THEN "
                                f"jsonb_build_object('spatial_record', encode(record_send(ROW({name})), 'hex')) END")
                    # JSON numérico puede retener ceros decimales que no alteran el valor.
                    elif column.type_code in (700, 701, 1700):
                        number = f"{name}::text::numeric" if column.type_code in (700, 701) else name
                        if conn.info.server_version >= 130000:
                            name = f"trim_scale({number})"
                        else:
                            name = (f"regexp_replace(regexp_replace({number}::text, "
                                    r"'(\.\d*?)0+$', '\1'), '\.$', '')::numeric")
                    fields.append(name)
                # ROW asigna nombres por posición y conserva los NULL y el orden de columnas.
                # Solo las huellas con sal efímera salen del servidor, incluso para SELECT *.
                body = f"FROM (\n{query}\n) AS q({', '.join(aliases)})"
                cur.execute(f"SELECT sha256(convert_to('{self.salt}' || to_jsonb(ROW({', '.join(fields)}))::text, "
                            f"'UTF8')) {body} LIMIT {self.max_rows + 1}")
                hashes = cur.fetchall()
                if len(hashes) > self.max_rows:
                    return "row_limit", None
                return "ok", (len(columns), hashes)
        except self.driver.Error as exc:
            code = exc.sqlstate or ""
            if not code or code.startswith(("08", "53", "57P", "58")) or conn.closed:
                raise
            if code == "57014":
                return "timeout", None
            if code == "42501":
                return "permission_denied", None
            return f"sql_error_{code}", None
