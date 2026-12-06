# causal-ga-dml

Código, datos simulados y resultados del artículo

> **Especificación automatizada en descubrimiento causal: Desde un enfoque genético**

Autor: **Diego Alonso Córdova Ayala** ([ORCID 0009-0003-6605-6330](https://orcid.org/0009-0003-6605-6330))
Doctorado en Ciencias e Ingeniería Estadística, Universidad Nacional de Ingeniería (UNI), Lima, Perú
Contacto: diego.cordova.a@uni.pe · Versión del código: **1.0.0** · Licencia: MIT

---

## 1. Qué resuelve

El Modelado Causal Estructural exige un Grafo Acíclico Dirigido (DAG) correctamente
especificado antes de estimar un efecto de intervención. Este repositorio evalúa una
alternativa a la especificación manual: **descubrir el DAG con un algoritmo genético (AG)
basado en ordenamientos y pasar su conjunto de ajuste a un estimador Double Machine
Learning (DML)**. La pregunta empírica es si la estructura recuperada basta para que el
DML entregue el mismo efecto que se obtendría con el DAG verdadero.

Se responde sobre la red bayesiana de referencia **ALARM** (37 nodos, 46 aristas), con
el efecto del gasto cardíaco (`CO`) sobre la presión arterial (`BP`), y se contrasta el
AG con Hill-Climbing sobre el mismo score, con el algoritmo PC-stable y con una búsqueda
aleatoria de ordenamientos de igual presupuesto.

## 2. Datos

**El repositorio no usa ni contiene ninguna base de datos externa.**

- La red ALARM se lee del archivo `pgmpy/utils/example_models/alarm.bif.gz`, incluido en
  el paquete `pgmpy` (es la red del repositorio bnlearn). No se descarga nada.
- Cada réplica simula 5,000 observaciones por muestreo directo de la
  distribución conjunta, con una semilla fija (`src/causal_ga_dml/data.py`).
- Las categorías se codifican como enteros respetando su orden natural
  (`LOW` = 0, `NORMAL` = 1, `HIGH` = 2; `ZERO` antes de `LOW`; `FALSE` = 0, `TRUE` = 1).
  La única variable nominal, `INTUBATION`, conserva el orden declarado en la red.
- Son datos sintéticos: no hay datos personales ni de terceros y no se requiere
  consentimiento informado.
- Las 30 muestras se regeneran de forma idéntica con `make all`; los resultados de cada
  réplica están en `results/replicas/`.

## 3. Resultado principal

Estudio Monte Carlo con **30 réplicas independientes** (media ± desviación estándar):

| Método | F1 esqueleto | Recall esqueleto | F1 dirigido | SHD | Cobertura de confusores | Contaminación | ATE estimado | \|Sesgo\| vs. oráculo | Tiempo |
|---|---|---|---|---|---|---|---|---|---|
| AG (este trabajo) | 0,691 ± 0,025 | 0,849 ± 0,029 | 0,535 ± 0,049 | 43,8 ± 4,3 | 1,000 | 0,0 % | 0,517 ± 0,032 | 0,0039 | 1,9 s |
| Hill-Climbing (BIC) | 0,660 ± 0,021 | 0,846 ± 0,027 | 0,347 ± 0,055 | 58,7 ± 4,7 | 0,683 | 16,7 % | 0,508 ± 0,033 | 0,0203 | 0,6 s |
| PC-stable (Fisher-z) | 0,738 ± 0,019 | 0,828 ± 0,021 | 0,498 ± 0,043 | 39,5 ± 2,9 | 1,000 | 20,0 % | 0,517 ± 0,031 | 0,0000 | 0,3 s |
| Búsqueda aleatoria (ablación) | 0,648 ± 0,028 | 0,844 ± 0,027 | 0,439 ± 0,062 | 54,8 ± 6,0 | 0,767 | 6,7 % | 0,514 ± 0,028 | 0,0122 | 2,9 s |

Referencias: ATE con el DAG verdadero (oráculo) = **0,517 ± 0,031**; ATE sin
ajuste = 0,435 ± 0,014. Valor exacto calculado desde la red: **0,507**
con ajuste y 0,433 sin ajuste.

Lectura:

1. **El AG recupera el 100 % de los confusores verdaderos en las 30 réplicas y nunca
   invierte la arista tratamiento–resultado.** Su efecto (0,517 ± 0,032) coincide
   con el del oráculo y queda cerca del valor exacto; el modelo sin ajuste subestima el
   efecto (0,435 ± 0,014).
2. **Entre los métodos basados en score el AG es el mejor**: supera al Hill-Climbing y a
   la búsqueda aleatoria de igual presupuesto (2,400 ordenamientos) en F1 dirigido y
   en SHD. La ventaja viene de la búsqueda evolutiva, no de la representación.
3. **PC-stable obtiene el mejor esqueleto y el SHD más bajo**, y también recupera todos los
   confusores. El AG lo supera en F1 dirigido. La contaminación del PC
   (20,0 %) corresponde a réplicas en
   que orienta `BP -> CO`; como el resultado se excluye del conjunto de ajuste, no altera
   la estimación.

Los tres refutadores aprueban en el 100 % de las réplicas: causa común aleatoria
0,510 ± 0,030, tratamiento placebo 0,003 ± 0,013 y
submuestra al 80 % 0,518 ± 0,039.

## 4. Instalación

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/diego-555-dmg/causal-ga-dml.git
cd causal-ga-dml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Con conda: `conda env create -f environment.yml && conda activate causal-ga-dml`.

## 5. Reproducción

```bash
make verify     # ~30 s: reejecuta 3 réplicas y las compara con las publicadas
make all        # ~5 min: las 30 réplicas, tablas y figuras
make test       # 55 pruebas
```

Sin `make`:

```bash
python scripts/verify_reproduction.py --reps 3
python scripts/run_multiseed.py --reps 30
python scripts/make_document_tables.py --config configs/multiseed.yaml
python -m pytest
```

`make all` escribe `results/multiseed_30.json`, `results/replicas/`,
`results/tablas_articulo/` y las figuras de `figures/`. La ejecución es resumible: cada
réplica se guarda por separado y, si el proceso se interrumpe, basta relanzarlo.

En Google Colab:

```
!git clone https://github.com/diego-555-dmg/causal-ga-dml.git
%cd causal-ga-dml
!pip install -q -r requirements.txt
!python scripts/verify_reproduction.py --reps 3
!python scripts/run_multiseed.py --reps 30
!python scripts/make_document_tables.py --config configs/multiseed.yaml
```

## 6. Correspondencia con el artículo

| Elemento del artículo | Archivo |
|---|---|
| Tabla 1 | `results/tablas_articulo/tabla1_recuperacion_estructural.csv` |
| Tabla 2 | `results/tablas_articulo/tabla2_conjunto_ajuste.csv` |
| Tabla 3 | `results/tablas_articulo/tabla3_efecto_y_robustez.csv` |
| Figura 1 | `figures/fig1_dags.png` |
| Figura 2 | `figures/fig3_comparacion_metodos.png` |
| Figura 3 | `figures/fig4_distribucion_ate.png` |
| Corrida de referencia (semilla 42) | `results/single_seed42.json` |
| Sensibilidad del PC al desempate | `results/tablas_articulo/sensibilidad_pc.csv` |
| Hiperparámetros y entorno | `results/tablas_articulo/hiperparametros.csv`, `entorno.csv` |

`figures/fig2_convergencia.png` (convergencia del AG) es material complementario.

## 7. Estructura

```
causal-ga-dml/
├── configs/                   # default.yaml (semilla 42), multiseed.yaml (30 réplicas), quick.yaml
├── src/causal_ga_dml/
│   ├── data.py                # red ALARM, simulación y codificación ordinal
│   ├── scoring.py             # score gaussiano BIC descomponible
│   ├── ga.py                  # algoritmo genético basado en ordenamientos
│   ├── baselines.py           # Hill-Climbing, PC-stable y búsqueda aleatoria
│   ├── metrics.py             # SHD, precisión/recall/F1, calidad del ajuste
│   ├── dml.py                 # Double Machine Learning con cross-fitting
│   ├── refuters.py            # refutadores de robustez
│   ├── truth.py               # valor exacto del efecto en la red
│   ├── experiment.py          # orquestación y agregación Monte Carlo
│   ├── plots.py, cli.py, config.py, seeds.py
├── scripts/                   # run_single, run_replicas, run_multiseed, aggregate,
│                              # make_document_tables, verify_reproduction
├── tests/                     # 55 pruebas
├── docs/                      # METHODS.md y REPRODUCIBILITY.md
├── results/                   # resultados publicados (regenerables)
└── figures/                   # figuras publicadas (regenerables)
```

## 8. Hiperparámetros

Todos están en `configs/*.yaml` y se guardan junto a los resultados.

| Bloque | Parámetro | Valor |
|---|---|---|
| Datos | red / observaciones / tratamiento / resultado | ALARM / 5,000 / `CO` / `BP` |
| Score | penalización BIC / regularización | 3,5 / 1e-06 |
| AG | población / generaciones / grado de entrada máximo | 40 / 60 / 4 |
| AG | p. cruce / p. mutación / torneo / elitismo | 0,90 / 0,30 / 3 / 2 |
| DML | particiones / árboles / profundidad | 2 / 100 / 6 |
| PC-stable | α / tamaño máximo del condicionante | 0,01 / 3 |
| Hill-Climbing | iteraciones máximas | 200 |
| Búsqueda aleatoria | ordenamientos evaluados | 2,400 (población × generaciones) |
| Monte Carlo | réplicas / semilla maestra | 30 / 42 |

## 9. Reproducibilidad

- **Semillas.** Una semilla maestra (42) gobierna todo; las de las réplicas se derivan
  con `numpy.random.SeedSequence` y quedan registradas en los resultados.
- **Desempates fijos.** El score se calcula desde momentos exactos de los datos enteros
  y con aritmética que no depende de la biblioteca BLAS; la población del AG se ordena
  con desempate estable y el Hill-Climbing resuelve los empates con el generador de la
  réplica. Detalle en [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
- **Comprobación.** `make verify` indica si su máquina reproduce las réplicas publicadas.
- **Entorno.** Cada archivo de resultados incluye el sistema operativo, la versión de
  Python y las versiones exactas de las librerías.

## 10. Limitaciones

1. La orientación de aristas dentro de una clase de equivalencia de Markov no es
   identificable con datos observacionales; de ahí la brecha entre el F1 de esqueleto y
   el dirigido.
2. Las variables ordinales se puntúan con un score gaussiano; un score para datos
   discretos podría mejorar la orientación.
3. La validación usa una sola red simulada y un solo par tratamiento–resultado.
4. Se asume suficiencia causal (sin confusores latentes).

## 11. Versiones

Esta es la primera versión, corresponde a la versión 1.0.0

## 12. Cita

Use [`CITATION.cff`](CITATION.cff). Red de referencia:

> Beinlich, I. A., Suermondt, H. J., Chavez, R. M., & Cooper, G. F. (1989). The ALARM
> monitoring system: A case study with two probabilistic inference techniques for belief
> networks. En *AIME 89* (pp. 247–256). Springer.
> https://doi.org/10.1007/978-3-642-93437-7_28

## 13. Contexto y licencia

MIT — ver [LICENSE](LICENSE).
