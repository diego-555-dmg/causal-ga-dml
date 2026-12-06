"""Simulación de datos observacionales a partir de una red bayesiana de referencia.

La red ALARM (Beinlich et al., 1989) actúa como *verdad fundamental*: su DAG es
conocido, lo que permite evaluar objetivamente la calidad de la estructura
recuperada, algo imposible con datos reales.

Origen de los datos
-------------------
No se usa ninguna base de datos externa. La red se lee del archivo
``pgmpy/utils/example_models/alarm.bif.gz``, que viene dentro del paquete pgmpy
(es la red del repositorio bnlearn), y las observaciones se generan por muestreo
directo de su distribución conjunta con una semilla fija.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import pandas as pd

# Orden natural de las escalas ordenadas de ALARM.
_ORDINAL_RANK = {"ZERO": 0, "LOW": 1, "NORMAL": 2, "HIGH": 3}
_BOOLEAN_RANK = {"FALSE": 0, "TRUE": 1}


def load_true_dag(network: str = "alarm") -> nx.DiGraph:
    """Devuelve el DAG verdadero de una red bayesiana de referencia de pgmpy.

    Se usa ``pgmpy.utils.get_example_model``, que lee el archivo incluido en el
    paquete y no requiere conexión a internet.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pgmpy.utils import get_example_model

        model = get_example_model(network)

    dag = nx.DiGraph()
    dag.add_nodes_from(model.nodes())
    dag.add_edges_from(model.edges())
    dag.graph["pgmpy_model"] = model
    return dag


def ordered_states(states: Sequence[str]) -> List[str]:
    """Ordena los estados de una variable según su escala natural.

    * Escalas ordenadas (ZERO < LOW < NORMAL < HIGH): orden natural.
    * Variables lógicas: FALSE < TRUE.
    * Variables nominales (p. ej. INTUBATION): el orden declarado en la red.
    """
    states = [str(s) for s in states]
    if all(s in _ORDINAL_RANK for s in states):
        return sorted(states, key=_ORDINAL_RANK.__getitem__)
    if all(s in _BOOLEAN_RANK for s in states):
        return sorted(states, key=_BOOLEAN_RANK.__getitem__)
    return states


def state_codes(model) -> Dict[str, Dict[str, int]]:
    """Mapa variable -> {estado: código entero} con la codificación ordinal."""
    codes: Dict[str, Dict[str, int]] = {}
    for node in model.nodes():
        states = model.get_cpds(node).state_names[node]
        codes[node] = {s: i for i, s in enumerate(ordered_states(states))}
    return codes


def simulate(
    network: str = "alarm",
    n_samples: int = 5000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, nx.DiGraph]:
    """Simula `n_samples` observaciones por muestreo directo de la conjunta.

    Las variables categóricas se codifican **ordinalmente** como enteros
    respetando el orden natural de sus categorías (LOW = 0, NORMAL = 1,
    HIGH = 2; ver :func:`ordered_states`). Es la aproximación estándar para
    aplicar puntajes gaussianos escalables a datos ordinales; su impacto se
    discute entre las limitaciones del estudio.

    Returns
    -------
    (DataFrame, DiGraph)
        Muestra numérica y DAG verdadero.
    """
    dag = load_true_dag(network)
    model = dag.graph["pgmpy_model"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = model.simulate(n_samples=n_samples, seed=seed, show_progress=False)

    codes = state_codes(model)
    df_num = pd.DataFrame(
        {col: df[col].astype(str).map(codes[col]).astype(float) for col in df.columns},
        index=df.index,
    )
    if df_num.isna().any().any():  # pragma: no cover - estado no previsto
        raise ValueError("Se encontró un estado sin código ordinal asignado.")

    # Orden de columnas determinista: evita que un cambio de orden interno de
    # pgmpy altere los resultados entre versiones.
    df_num = df_num.reindex(sorted(df_num.columns), axis=1)
    return df_num, dag
