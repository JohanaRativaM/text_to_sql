# Ejemplo de inferencia Text-to-SQL

**Modelo:** Qwen/Qwen2.5-Coder-7B-Instruct, sin entrenamiento adicional.

## Prompt enviado al modelo

Genera una consulta SQL para SQLite usando el siguiente esquema.
Responde únicamente con SQL, sin explicaciones.
Utiliza solo las tablas y columnas proporcionadas.

### Esquema

CREATE TABLE programas (
    id INTEGER PRIMARY KEY,
    nombre TEXT
);

CREATE TABLE estudiantes (
    id INTEGER PRIMARY KEY,
    nombre TEXT,
    edad INTEGER,
    programa_id INTEGER,
    FOREIGN KEY (programa_id) REFERENCES programas(id)
);

### Pregunta

¿Cuántos estudiantes del programa de Matemáticas tienen más de 20 años?

## Posible salida del modelo

```sql
SELECT COUNT(*)
FROM estudiantes AS e
JOIN programas AS p ON e.programa_id = p.id
WHERE p.nombre = 'Matemáticas'
  AND e.edad > 20;
```

## Evaluación

La consulta correcta del dataset no se incluye en el prompt.
El pipeline ejecuta la consulta generada y la consulta correcta
sobre la misma base de datos y compara sus resultados.

- Si los resultados son equivalentes, el puntaje es 1.
- Si son diferentes o la consulta generada falla, el puntaje es 0.