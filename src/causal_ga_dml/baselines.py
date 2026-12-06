"""Métodos de referencia para contrastar el algoritmo genético.

Se incluyen tres competidores, todos evaluados sobre exactamente los mismos
datos y, cuando aplica, con el mismo score, de modo que la comparación aísle el
efecto de la estrategia de búsqueda:

1. **Hill-Climbing con BIC gaussiano** (basado en score, búsqueda local voraz).
2. **PC-stable con test Fisher-z** (basado en restricciones de independencia
   condicional), con orientación de colisionadores, reglas de Meek y extensión
   consistente del CPDAG a un DAG.
3. **Búsqueda aleatoria de ordenamientos** (ablación): evalúa tantos
   ordenamientos aleatorios como individuos evalúa el AG y se queda con el
   mejor. Comparte con el AG la representación, la decodificación y el
   presupuesto; solo le faltan selección, cruce y mutación.
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from .ga import greedy_parents_from_order, parents_to_dag
from .scoring import SCORE_TOL, GaussianBICScore, correlation_matrix


# --------------------------------------------------------------------------- #
# 1. Hill-Climbing con el mismo score BIC gaussiano
# --------------------------------------------------------------------------- #
def hill_climbing(
    score: GaussianBICScore,
    nodes: Sequence[str],
    max_indegree: int = 4,
    max_iter: int = 200,
    seed: Optional[int] = None,
) -> nx.DiGraph:
    """Búsqueda local voraz con operadores de adición, borrado e inversión.

    Parte del grafo vacío y aplica en cada iteración el movimiento que más
    incrementa el score global, verificando aciclicidad.

    Desempate. Con un score gaussiano, añadir ``u -> v`` o ``v -> u`` mejora lo
    mismo salvo el redondeo, de modo que la orientación de esas aristas es
    arbitraria. Los movimientos cuya mejora dista menos de ``SCORE_TOL`` de la
    mejor se consideran empatados. Con `seed` se elige uno al azar con un
    generador propio (reproducible y sin favorecer a ninguna variable por su
    nombre); sin `seed` gana el primero en el orden de recorrido.
    """
    nodes = list(nodes)
    rng = random.Random(seed) if seed is not None else None
    parents: Dict[str, List[str]] = {n: [] for n in nodes}
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)

    for _ in range(max_iter):
        moves: List[Tuple[float, str, str, str]] = []

        for u, v in itertools.permutations(nodes, 2):
            # --- adición ------------------------------------------------- #
            if not dag.has_edge(u, v) and not dag.has_edge(v, u):
                if len(parents[v]) < max_indegree and not nx.has_path(dag, v, u):
                    delta = (score.local_score(v, parents[v] + [u])
                             - score.local_score(v, parents[v]))
                    if delta > SCORE_TOL:
                        moves.append((delta, "add", u, v))

            # --- borrado -------------------------------------------------- #
            elif dag.has_edge(u, v):
                remaining = [p for p in parents[v] if p != u]
                delta = score.local_score(v, remaining) - score.local_score(v, parents[v])
                if delta > SCORE_TOL:
                    moves.append((delta, "del", u, v))

                # --- inversión -------------------------------------------- #
                if len(parents[u]) < max_indegree:
                    tmp = dag.copy()
                    tmp.remove_edge(u, v)
                    if not nx.has_path(tmp, u, v):
                        delta_rev = (
                            score.local_score(v, remaining)
                            - score.local_score(v, parents[v])
                            + score.local_score(u, parents[u] + [v])
                            - score.local_score(u, parents[u])
                        )
                        if delta_rev > SCORE_TOL:
                            moves.append((delta_rev, "rev", u, v))

        if not moves:
            break

        best = max(m[0] for m in moves)
        tied = [m for m in moves if m[0] >= best - SCORE_TOL]
        _, kind, u, v = tied[0] if rng is None else rng.choice(tied)
        if kind == "add":
            parents[v].append(u)
            dag.add_edge(u, v)
        elif kind == "del":
            parents[v].remove(u)
            dag.remove_edge(u, v)
        else:  # inversión
            parents[v].remove(u)
            dag.remove_edge(u, v)
            parents[u].append(v)
            dag.add_edge(v, u)

    return dag


# --------------------------------------------------------------------------- #
# 2. Algoritmo PC-stable con test de independencia condicional Fisher-z
# --------------------------------------------------------------------------- #
Edge = Tuple[str, str]


def _fisher_z_pvalue(corr: np.ndarray, idx: Dict[str, int], n: int,
                     x: str, y: str, cond: Sequence[str]) -> float:
    """p-valor del test Fisher-z de correlación parcial ``rho(x, y | cond)``."""
    variables = [x, y] + list(cond)
    positions = [idx[v] for v in variables]
    sub = corr[np.ix_(positions, positions)]
    try:
        precision = np.linalg.inv(sub)
    except np.linalg.LinAlgError:  # pragma: no cover - matriz singular
        return 1.0
    denominator = np.sqrt(precision[0, 0] * precision[1, 1])
    if not np.isfinite(denominator) or denominator <= 0:
        return 1.0
    rho = -precision[0, 1] / denominator
    rho = float(np.clip(rho, -0.999999, 0.999999))
    dof = n - len(cond) - 3
    if dof <= 0:
        return 1.0
    z = 0.5 * np.log((1 + rho) / (1 - rho)) * np.sqrt(dof)
    return float(2 * (1 - stats.norm.cdf(abs(z))))


def pc_skeleton(
    data: pd.DataFrame, alpha: float = 0.01, max_cond_set: int = 3,
) -> Tuple[Dict[str, Set[str]], Dict[FrozenSet[str], Set[str]]]:
    """Fase 1 de PC-stable (Colombo y Maathuis, 2014): esqueleto y separadores.

    En cada nivel los conjuntos condicionantes se toman de las adyacencias
    *al inicio* del nivel y se prueban desde ambos extremos de cada arista, de
    modo que el esqueleto no depende del orden de las variables.
    """
    nodes = sorted(data.columns)
    idx = {c: i for i, c in enumerate(data.columns)}
    n = len(data)
    corr = correlation_matrix(data) + 1e-8 * np.eye(data.shape[1])

    adj: Dict[str, Set[str]] = {v: set(nodes) - {v} for v in nodes}
    sepset: Dict[FrozenSet[str], Set[str]] = {}

    for level in range(max_cond_set + 1):
        snapshot = {v: frozenset(adj[v]) for v in nodes}
        if all(len(snapshot[v]) - 1 < level for v in nodes):
            break
        for x in nodes:
            for y in sorted(snapshot[x]):
                if y not in adj[x]:
                    continue
                candidates = sorted(snapshot[x] - {y})
                if len(candidates) < level:
                    continue
                for cond in itertools.combinations(candidates, level):
                    if _fisher_z_pvalue(corr, idx, n, x, y, cond) > alpha:
                        adj[x].discard(y)
                        adj[y].discard(x)
                        sepset[frozenset((x, y))] = set(cond)
                        break
    return adj, sepset


def orient_cpdag(
    adj: Dict[str, Set[str]], sepset: Dict[FrozenSet[str], Set[str]],
) -> Tuple[Set[Edge], Set[FrozenSet[str]]]:
    """Fase 2: colisionadores y reglas de Meek (R1 a R3). Devuelve el CPDAG.

    El resultado se da como (aristas dirigidas, aristas no dirigidas). Un par
    de colisionadores que pide orientar la misma arista en sentidos opuestos se
    deja sin orientar.
    """
    nodes = sorted(adj)
    arrows: Set[Edge] = set()
    for z in nodes:
        for x, y in itertools.combinations(sorted(adj[z]), 2):
            if y in adj[x]:
                continue
            if z not in sepset.get(frozenset((x, y)), set()):
                arrows.add((x, z))
                arrows.add((y, z))

    directed: Set[Edge] = {(u, v) for (u, v) in arrows if (v, u) not in arrows}
    undirected: Set[FrozenSet[str]] = {
        frozenset((x, y)) for x in nodes for y in adj[x]
    } - {frozenset(e) for e in directed}

    def creates_cycle(b: str, c: str) -> bool:
        graph = nx.DiGraph(list(directed))
        return graph.has_node(c) and graph.has_node(b) and nx.has_path(graph, c, b)

    changed = True
    while changed:
        changed = False
        for pair in sorted(tuple(sorted(e)) for e in undirected):
            for b, c in (pair, pair[::-1]):
                # R1: a -> b - c, con a y c no adyacentes  =>  b -> c
                r1 = any((a, b) in directed and a != c and c not in adj[a] for a in adj[b])
                # R2: b -> w -> c y b - c  =>  b -> c
                r2 = any((b, w) in directed and (w, c) in directed for w in adj[b] & adj[c])
                # R3: b - k -> c, b - l -> c, k y l no adyacentes, b - c  =>  b -> c
                ks = sorted(k for k in adj[b] & adj[c]
                            if frozenset((b, k)) in undirected and (k, c) in directed)
                r3 = any(l not in adj[k] for k, l in itertools.combinations(ks, 2))
                if (r1 or r2 or r3) and not creates_cycle(b, c):
                    directed.add((b, c))
                    undirected.discard(frozenset(pair))
                    changed = True
                    break
    return directed, undirected


def cpdag_to_dag(
    nodes: Sequence[str], directed: Set[Edge], undirected: Set[FrozenSet[str]],
    reverse_ties: bool = False,
) -> Tuple[nx.DiGraph, Dict[str, object]]:
    """Fase 3: extensión consistente del CPDAG a un DAG (Dor y Tarsi, 1992).

    Las aristas que el CPDAG deja sin orientar no son identificables con datos
    observacionales; cualquier miembro de la clase de equivalencia es igual de
    válido. El algoritmo elige uno recorriendo los nodos en orden alfabético
    (o inverso con ``reverse_ties=True``, que sirve para medir cuánto depende
    un resultado de esa elección).
    """
    order = sorted(nodes, reverse=reverse_ties)
    d_work, u_work = set(directed), set(undirected)
    result: Set[Edge] = set(directed)
    remaining = set(nodes)

    def linked(a: str, b: str) -> bool:
        return frozenset((a, b)) in u_work or (a, b) in d_work or (b, a) in d_work

    extensible = True
    while remaining:
        chosen = None
        for x in order:
            if x not in remaining:
                continue
            if any((x, y) in d_work for y in remaining):
                continue  # no es sumidero
            und_nb = [y for y in remaining if frozenset((x, y)) in u_work]
            all_nb = [y for y in remaining if y != x and linked(x, y)]
            if all(all(z == y or linked(y, z) for z in all_nb) for y in und_nb):
                chosen = (x, und_nb)
                break
        if chosen is None:
            extensible = False
            break
        x, und_nb = chosen
        for y in und_nb:
            result.add((y, x))
            u_work.discard(frozenset((x, y)))
        d_work = {e for e in d_work if x not in e}
        remaining.discard(x)

    dag = nx.DiGraph()
    dag.add_nodes_from(sorted(nodes))
    cycles_fixed = 0
    # Aristas dirigidas: si los errores muestrales dejaron un ciclo, se omite
    # la arista que lo cierra.
    for u, v in sorted(result):
        if nx.has_path(dag, v, u):
            cycles_fixed += 1
            continue
        dag.add_edge(u, v)
    # Si el CPDAG no admite extensión, las aristas restantes se orientan en el
    # orden fijo evitando ciclos.
    for pair in sorted(tuple(sorted(e, reverse=reverse_ties)) for e in u_work):
        a, b = pair
        if dag.has_edge(a, b) or dag.has_edge(b, a):
            continue
        if not nx.has_path(dag, b, a):
            dag.add_edge(a, b)
        elif not nx.has_path(dag, a, b):
            dag.add_edge(b, a)

    info = {
        "aristas_no_orientadas_cpdag": len(undirected),
        "extension_consistente": bool(extensible),
        "ciclos_corregidos": int(cycles_fixed),
    }
    return dag, info


def pc_algorithm(
    data: pd.DataFrame,
    alpha: float = 0.01,
    max_cond_set: int = 3,
    reverse_ties: bool = False,
    return_info: bool = False,
):
    """PC-stable con test Fisher-z, reglas de Meek y extensión a DAG.

    Devuelve un DAG para poder derivar un conjunto de ajuste con la misma regla
    que los demás métodos (los padres del tratamiento). Con ``return_info=True``
    devuelve además un diccionario con el número de aristas que el CPDAG dejó
    sin orientar y si la extensión fue consistente.
    """
    adj, sepset = pc_skeleton(data, alpha, max_cond_set)
    directed, undirected = orient_cpdag(adj, sepset)
    dag, info = cpdag_to_dag(list(data.columns), directed, undirected, reverse_ties)
    info["aristas_dirigidas_cpdag"] = len(directed)
    return (dag, info) if return_info else dag


# --------------------------------------------------------------------------- #
# 3. Ablación: búsqueda aleatoria de ordenamientos con el presupuesto del AG
# --------------------------------------------------------------------------- #
def random_search_baseline(
    score: GaussianBICScore,
    nodes: Sequence[str],
    max_indegree: int = 4,
    seed: int = 42,
    n_orders: int = 1,
) -> nx.DiGraph:
    """Mejor DAG entre `n_orders` ordenamientos aleatorios.

    Aísla la contribución de la búsqueda evolutiva. Con
    ``n_orders = población x generaciones`` evalúa exactamente tantos
    ordenamientos como el AG, con la misma decodificación avara.
    """
    rng = random.Random(seed)
    nodes = list(nodes)
    best_parents, best_fitness = None, -np.inf

    for _ in range(max(1, n_orders)):
        order = nodes[:]
        rng.shuffle(order)
        parents, fitness = greedy_parents_from_order(order, score, max_indegree)
        if fitness > best_fitness + SCORE_TOL:
            best_parents, best_fitness = parents, fitness

    assert best_parents is not None
    return parents_to_dag(best_parents, nodes)
