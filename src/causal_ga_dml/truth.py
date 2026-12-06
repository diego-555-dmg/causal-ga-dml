"""Valor exacto del efecto en la red de referencia.

Como la red bayesiana es conocida, el parámetro que estima el DML puede
calcularse sin error muestral por inferencia exacta. Esto permite comparar las
estimaciones con la verdad y no solo con el oráculo (el DML que usa el conjunto
de ajuste del DAG verdadero), que también es una estimación.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Dict, Sequence

from .data import load_true_dag, state_codes


def exact_effects(network: str, treatment: str, outcome: str,
                  adjustment: Sequence[str] | None = None) -> Dict[str, object]:
    """Parámetros poblacionales exactos para el par (tratamiento, resultado).

    Devuelve:

    * ``sin_ajuste``: pendiente poblacional de Y sobre T, ``Cov(T, Y) / Var(T)``.
    * ``ajustado``: parámetro del modelo parcialmente lineal al ajustar por
      `adjustment`, ``E[Cov(T, Y | Z)] / E[Var(T | Z)]``. Es el límite al que
      converge el DML cuando las funciones de estorbo se estiman bien.
    * ``media_do``: ``E[Y | do(T = t)]`` para cada nivel de T, por la fórmula de
      ajuste.

    Si `adjustment` es ``None`` se usan los padres del tratamiento en el DAG
    verdadero.
    """
    from pgmpy.inference import VariableElimination

    dag = load_true_dag(network)
    model = dag.graph["pgmpy_model"]
    codes = state_codes(model)
    if adjustment is None:
        adjustment = sorted(p for p in dag.predecessors(treatment) if p != outcome)
    adjustment = list(adjustment)
    variables = adjustment + [treatment, outcome]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        factor = VariableElimination(model).query(variables, show_progress=False)
    names = factor.state_names
    order = list(factor.variables)
    pos = {v: order.index(v) for v in variables}

    cells = []
    for index in itertools.product(*[range(len(names[v])) for v in order]):
        p = float(factor.values[index])
        if p <= 0.0:
            continue
        state = {v: names[v][index[pos[v]]] for v in variables}
        z = tuple(state[v] for v in adjustment)
        cells.append((z, state[treatment], float(codes[treatment][state[treatment]]),
                      float(codes[outcome][state[outcome]]), p))

    e_t = sum(p * t for _, _, t, _, p in cells)
    e_y = sum(p * y for _, _, _, y, p in cells)
    cov_ty = sum(p * t * y for _, _, t, y, p in cells) - e_t * e_y
    var_t = sum(p * t * t for _, _, t, _, p in cells) - e_t * e_t

    num = den = 0.0
    mean_do: Dict[str, float] = {}
    for z in sorted({c[0] for c in cells}):
        group = [c for c in cells if c[0] == z]
        pz = sum(c[4] for c in group)
        et = sum(c[4] * c[2] for c in group) / pz
        ey = sum(c[4] * c[3] for c in group) / pz
        num += pz * (sum(c[4] * c[2] * c[3] for c in group) / pz - et * ey)
        den += pz * (sum(c[4] * c[2] * c[2] for c in group) / pz - et * et)
        for level in codes[treatment]:
            sub = [c for c in group if c[1] == level]
            ps = sum(c[4] for c in sub)
            if ps > 0:
                mean_do[level] = mean_do.get(level, 0.0) + pz * sum(c[4] * c[3] for c in sub) / ps

    return {
        "conjunto_ajuste": adjustment,
        "sin_ajuste": round(cov_ty / var_t, 4),
        "ajustado": round(num / den, 4),
        "media_do": {k: round(v, 4) for k, v in sorted(mean_do.items(),
                                                       key=lambda kv: codes[treatment][kv[0]])},
        "codigos_tratamiento": codes[treatment],
        "codigos_resultado": codes[outcome],
    }
