## Métrica de evaluación: Execution Accuracy (EX)

Execution Accuracy mide la proporción de ejemplos en los que la consulta
generada produce un resultado equivalente al de la consulta correcta.

### Fórmula

$$
\mathrm{EX} =
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}\left[
\operatorname{Exec}(\widehat{SQL}_i, D_i)
\equiv
\operatorname{Exec}(SQL_i^{gold}, D_i)
\right]
$$

### Elementos de la fórmula

- $N$: número total de ejemplos evaluados.
- $i$: índice del ejemplo que se está evaluando.
- $\widehat{SQL}_i$: consulta SQL generada por el modelo para el ejemplo $i$.
- $SQL_i^{gold}$: consulta SQL correcta del dataset para el ejemplo $i$.
- $D_i$: base de datos del ejemplo $i$, sobre la cual se ejecutan ambas consultas.
- $\operatorname{Exec}(SQL, D)$: resultado de ejecutar la consulta $SQL$ sobre la base de datos $D$.
- $\equiv$: indica que los resultados son equivalentes, aunque las consultas estén escritas de forma diferente.
- $\mathbf{1}[\cdot]$: función indicadora; vale 1 si se cumple la condición entre corchetes y 0 si no se cumple.

Una consulta generada que no puede ejecutarse recibe un puntaje de 0.

### Ejemplo numérico

Supongamos que evaluamos cinco preguntas cuyas bases están disponibles
y cuyas consultas de referencia se ejecutan correctamente:

| Ejemplo | Resultado correcto | Resultado del modelo | Puntaje |
|---|---:|---:|---:|
| 1 | 15 | 15 | 1 |
| 2 | 8 | 6 | 0 |
| 3 | 42 | 42 | 1 |
| 4 | 10 | Error de ejecución | 0 |
| 5 | 3 | 3 | 1 |

Sumamos los puntajes y dividimos entre el total de ejemplos:

$$
\mathrm{EX}
=
\frac{1 + 0 + 1 + 0 + 1}{5}
=
\frac{3}{5}
=
0.60
$$

Expresado como porcentaje:

$$
\mathrm{EX} = 0.60 \times 100 = 60\%
$$

El modelo produjo resultados correctos en **3 de las 5 preguntas**,
por lo que su Execution Accuracy es **60 %**.