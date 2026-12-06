"""Score gaussiano BIC descomponible basado en la matriz de covarianza.

La varianza residual de un nodo dado un conjunto de padres se obtiene por
complemento de Schur (varianza parcial). Esto evita recorrer los datos en cada
evaluación de aptitud: el costo pasa de O(n·p) por evaluación a O(|Pa|^3), lo
que hace viable ejecutar decenas de miles de evaluaciones dentro del AG.

Determinismo numérico
---------------------
Los datos son enteros (códigos ordinales), de modo que los productos cruzados
``X'X`` son exactos en doble precisión sea cual sea el orden de las sumas. La
matriz de correlación se deriva de esos momentos exactos con operaciones
elemento a elemento, y el complemento de Schur se resuelve con una eliminación
gaussiana escrita en Python puro. Así el score no depende de la biblioteca BLAS
ni de las instrucciones vectoriales del procesador, que es lo que hacía que dos
máquinas resolvieran los empates de forma distinta.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

# Tolerancia común para decidir si un score mejora a otro. Las diferencias
# menores se tratan como empate y se resuelven por un orden fijo.
SCORE_TOL = 1e-9


def correlation_matrix(data: pd.DataFrame) -> np.ndarray:
    """Matriz de correlación calculada desde momentos exactos.

    Para datos con valores enteros el resultado no depende de BLAS ni de
    la máquina; para datos continuos coincide con ``numpy.corrcoef``
    salvo el redondeo habitual.
    """
    X = np.asarray(data.values, dtype=float)
    n = X.shape[0]
    sums = X.sum(axis=0)
    cross = X.T @ X
    cov = (cross - np.outer(sums, sums) / n) / n
    std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    std = np.where(std > 0, std, 1.0)  # una variable constante no correlaciona con nada
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return corr


def _schur_residual(cii: float, spi: List[float], spp: List[List[float]]) -> float:
    """``cii - spi' spp^{-1} spi`` por eliminación gaussiana con pivoteo parcial.

    Python puro: aritmética IEEE 754 sin vectorizar, reproducible entre máquinas.
    """
    k = len(spi)
    a = [row[:] + [spi[r]] for r, row in enumerate(spp)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-300:
            return cii
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, k):
            factor = a[r][col] / a[col][col]
            if factor != 0.0:
                for c in range(col, k + 1):
                    a[r][c] -= factor * a[col][c]
    x = [0.0] * k
    for r in range(k - 1, -1, -1):
        acc = a[r][k]
        for c in range(r + 1, k):
            acc -= a[r][c] * x[c]
        x[r] = acc / a[r][r]
    return cii - math.fsum(spi[r] * x[r] for r in range(k))


class GaussianBICScore:
    """Score BIC gaussiano local y descomponible.

    Para un nodo :math:`X_i` con padres :math:`Pa_i`:

    .. math::
        \\mathrm{score}(X_i \\mid Pa_i) =
        -\\frac{n}{2}\\log \\hat{\\sigma}^2_{i \\mid Pa_i}
        - \\frac{\\lambda}{2}\\,k\\,\\log n

    donde :math:`\\hat{\\sigma}^2` es la varianza parcial de la variable
    estandarizada, :math:`k = |Pa_i| + 1` y :math:`\\lambda` es el factor de
    penalización (`penalty`). Con :math:`\\lambda = 1` se recupera el BIC
    clásico; valores mayores penalizan con más fuerza la complejidad y reducen
    los falsos positivos estructurales.
    """

    def __init__(self, data: pd.DataFrame, penalty: float = 3.5, ridge: float = 1e-6):
        self.columns: List[str] = list(data.columns)
        self._index: Dict[str, int] = {c: i for i, c in enumerate(self.columns)}
        self.n, self.p = data.shape

        # Covarianza de las variables estandarizadas (invarianza de escala).
        self.corr = correlation_matrix(data)
        self.cov = self.corr * (self.n / (self.n - 1)) + ridge * np.eye(self.p)
        self._cov_rows: List[List[float]] = self.cov.tolist()
        self.penalty = float(penalty)
        self._cache: Dict[Tuple[str, Tuple[str, ...]], float] = {}
        self.n_evaluations = 0

    # ------------------------------------------------------------------ #
    def residual_variance(self, node: str, parents: Sequence[str]) -> float:
        """Varianza parcial de `node` dado `parents` (complemento de Schur)."""
        i = self._index[node]
        cii = self._cov_rows[i][i]
        if not parents:
            return float(cii)
        P = [self._index[p] for p in parents]
        spp = [[self._cov_rows[a][b] for b in P] for a in P]
        spi = [self._cov_rows[a][i] for a in P]
        return float(max(_schur_residual(cii, spi, spp), 1e-8))

    def local_score(self, node: str, parents: Iterable[str]) -> float:
        """Score BIC local del nodo dado sus padres (memoizado)."""
        key = (node, tuple(sorted(parents)))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        var = self.residual_variance(node, key[1])
        k = len(key[1]) + 1  # coeficientes de regresión + varianza residual
        score = -0.5 * self.n * math.log(var) - 0.5 * self.penalty * k * math.log(self.n)

        self._cache[key] = score
        self.n_evaluations += 1
        return float(score)

    def graph_score(self, parents_map: Dict[str, Sequence[str]]) -> float:
        """Score global del DAG: suma de los scores locales (descomponibilidad).

        Se usa ``math.fsum``, cuyo resultado no depende del orden de los
        sumandos: dos ordenamientos que decodifican el mismo DAG obtienen
        exactamente la misma aptitud.
        """
        return float(math.fsum(self.local_score(node, pa) for node, pa in parents_map.items()))

    @property
    def cache_size(self) -> int:
        return len(self._cache)
