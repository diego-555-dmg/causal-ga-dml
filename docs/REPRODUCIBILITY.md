# Reproducibilidad

## 1. Cómo reproducir

```bash
pip install -r requirements.txt
make verify      # comprueba 3 réplicas contra las publicadas (~30 s)
make all         # experimento completo: 30 réplicas, tablas y figuras
```

En el entorno descrito abajo una réplica tarda unos 10 s y el estudio completo unos
5 minutos en un solo proceso.

## 2. Datos

No hay base de datos que descargar. La red ALARM viene dentro de `pgmpy`
(`pgmpy/utils/example_models/alarm.bif.gz`) y las muestras se generan con
`model.simulate(seed=...)`. Ver `src/causal_ga_dml/data.py`.

## 3. Semillas

| Nivel | Mecanismo | Valor |
|---|---|---|
| Semilla maestra | `configs/*.yaml` → `seed` | 42 |
| Semillas de réplica | `numpy.random.SeedSequence(42).spawn(30)` | derivadas |
| Simulación de datos | `model.simulate(seed=...)` de pgmpy | semilla de la réplica |
| Algoritmo genético | instancia local `random.Random(seed)` | semilla de la réplica |
| Hill-Climbing (desempates) | instancia local `random.Random(seed)` | semilla de la réplica |
| Búsqueda aleatoria | instancia local `random.Random(seed)` | semilla de la réplica |
| Bosques aleatorios y cross-fitting | `random_state` de scikit-learn | semilla de la réplica |
| Refutadores | `numpy.random.default_rng(seed)` | semilla de la réplica |

Las semillas usadas quedan en el campo `semillas` de `results/multiseed_30.json`.

## 4. Por qué el resultado no depende de la máquina

El score gaussiano es equivalente en score: muchas decisiones del AG y del Hill-Climbing
son empates exactos en teoría. Si el empate lo resuelve el redondeo, dos procesadores
pueden dar grafos distintos con el mismo código y las mismas versiones. El código lo evita en
tres puntos:

1. **Score.** Los datos son enteros, así que los productos cruzados son exactos sea cual
   sea el orden de las sumas. El complemento de Schur se resuelve en Python puro, sin
   BLAS ni instrucciones vectoriales.
2. **AG.** La aptitud se suma con `math.fsum` y la población se ordena por la aptitud
   redondeada a 6 decimales, con desempate por índice.
3. **Hill-Climbing.** Los movimientos a menos de 1e-9 del mejor se tratan como empate y
   se elige uno con el generador de la réplica.

`tests/test_reproducibility.py` comprueba que el AG y el Hill-Climbing devuelven el
mismo grafo cuando al score se le suma un ruido de 1e-12.

Esto no sustituye la comprobación empírica: ejecute `make verify` en su máquina. Los
resultados publicados se generaron en un único entorno (sección 5).

## 5. Entorno en que se generaron los resultados publicados

| Elemento | Valor |
|---|---|
| Sistema operativo | Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39 |
| Arquitectura | x86_64 |
| Núcleos lógicos | 2 |
| Python | 3.10.22 (CPython) |
| Aceleración por GPU | no utilizada |

| Librería | Versión |
|---|---|
| `numpy` | 2.2.6 |
| `pandas` | 2.3.3 |
| `networkx` | 3.4.2 |
| `scikit-learn` | 1.7.2 |
| `scipy` | 1.15.3 |
| `pgmpy` | 1.1.2 |
| `matplotlib` | 3.10.9 |
| `pyyaml` | 6.0.3 |

Las versiones están fijadas en `requirements.txt`.

## 6. Hiperparámetros

Se declaran en `configs/*.yaml` y se guardan dentro de cada archivo de resultados (campo
`configuracion`). Ver la tabla del README o `results/tablas_articulo/hiperparametros.csv`.

## 7. Fuentes conocidas de variación

| Fuente | Efecto | Mitigación |
|---|---|---|
| Versión de pgmpy | Cambios en el muestreador o en los modelos de ejemplo | Versión fijada; las columnas se ordenan alfabéticamente |
| Versión de scikit-learn | Cambios en el bosque aleatorio alteran los residuos | Versión fijada |
| Biblioteca matemática del sistema | Diferencias de un bit en `log` entre sistemas operativos | Tolerancias y desempates de la sección 4 |
| Paralelismo | Reducciones no deterministas | `n_jobs=1` en el DML |

## 8. Corrida de referencia

`results/single_seed42.json` guarda la corrida con la semilla 42, incluidos los grafos.
En ella el AG devuelve 65 aristas: 32 coinciden en
dirección con el DAG verdadero y 6 quedan invertidas.
