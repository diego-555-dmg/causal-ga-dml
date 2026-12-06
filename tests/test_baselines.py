"""Pruebas de los métodos de referencia."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causal_ga_dml.baselines import (
    cpdag_to_dag, hill_climbing, orient_cpdag, pc_algorithm, pc_skeleton,
    random_search_baseline,
)
from causal_ga_dml.scoring import GaussianBICScore


@pytest.fixture
def cadena() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    a = rng.normal(size=1200)
    b = 1.5 * a + 0.25 * rng.normal(size=1200)
    c = 1.5 * b + 0.25 * rng.normal(size=1200)
    d = rng.normal(size=1200)  # variable aislada
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d})


@pytest.fixture
def colisionador() -> pd.DataFrame:
    """X -> Z <- Y y Z -> W, con X e Y independientes."""
    rng = np.random.default_rng(8)
    n = 3000
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    z = x + y + 0.5 * rng.normal(size=n)
    w = z + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"W": w, "X": x, "Y": y, "Z": z})


def test_hill_climbing_devuelve_un_dag(cadena):
    score = GaussianBICScore(cadena)
    g = hill_climbing(score, list(cadena.columns))
    assert nx.is_directed_acyclic_graph(g)


def test_hill_climbing_recupera_el_esqueleto_de_la_cadena(cadena):
    score = GaussianBICScore(cadena)
    g = hill_climbing(score, list(cadena.columns))
    esqueleto = {frozenset(e) for e in g.edges()}
    assert frozenset({"A", "B"}) in esqueleto
    assert frozenset({"B", "C"}) in esqueleto


def test_hill_climbing_con_semilla_es_reproducible_y_desempata_al_azar(cadena):
    nodos = list(cadena.columns)
    grafos = [frozenset(hill_climbing(GaussianBICScore(cadena), nodos, seed=s).edges())
              for s in range(12)]
    assert grafos[3] == frozenset(hill_climbing(GaussianBICScore(cadena), nodos, seed=3).edges())
    # La orientación de una cadena no es identificable: el azar produce más de una.
    assert len(set(grafos)) > 1
    assert all({frozenset("AB"), frozenset("BC")} <= {frozenset(e) for e in g} for g in grafos)


def test_pc_devuelve_un_dag_y_aisla_la_variable_independiente(cadena):
    g = pc_algorithm(cadena, alpha=0.01, max_cond_set=2)
    assert nx.is_directed_acyclic_graph(g)
    assert g.degree("D") == 0
    assert {frozenset(e) for e in g.edges()} == {frozenset("AB"), frozenset("BC")}


def test_pc_no_orienta_una_cadena_y_su_extension_no_crea_colisionadores(cadena):
    adj, sepset = pc_skeleton(cadena, alpha=0.01, max_cond_set=2)
    dirigidas, no_dirigidas = orient_cpdag(adj, sepset)
    assert dirigidas == set()
    assert no_dirigidas == {frozenset("AB"), frozenset("BC")}
    for inverso in (False, True):
        g, info = cpdag_to_dag(list(cadena.columns), dirigidas, no_dirigidas, inverso)
        assert info["extension_consistente"]
        assert not (g.has_edge("A", "B") and g.has_edge("C", "B"))


def test_pc_orienta_el_colisionador_y_aplica_la_regla_de_meek(colisionador):
    g, info = pc_algorithm(colisionador, alpha=0.01, max_cond_set=2, return_info=True)
    assert g.has_edge("X", "Z") and g.has_edge("Y", "Z")   # colisionador
    assert g.has_edge("Z", "W")                             # regla R1 de Meek
    assert info["aristas_no_orientadas_cpdag"] == 0


def test_esqueleto_pc_no_depende_del_orden_de_las_columnas(colisionador):
    adj_a, _ = pc_skeleton(colisionador, 0.01, 2)
    adj_b, _ = pc_skeleton(colisionador[["Z", "Y", "X", "W"]], 0.01, 2)
    assert adj_a == adj_b


def test_un_triangulo_sin_colisionadores_queda_sin_orientar():
    dirigidas, no_dirigidas = orient_cpdag(
        {"a": {"b", "c"}, "b": {"a", "c"}, "c": {"a", "b"}}, {})
    assert dirigidas == set() and len(no_dirigidas) == 3


def test_regla_de_meek_r3():
    # b - k -> c, b - l -> c, con k y l no adyacentes, y b - c  =>  b -> c
    adj = {"b": {"k", "l", "c"}, "k": {"b", "c"}, "l": {"b", "c"}, "c": {"b", "k", "l"}}
    dirigidas, no_dirigidas = orient_cpdag(adj, {frozenset(("k", "l")): {"b"}})
    assert ("k", "c") in dirigidas and ("l", "c") in dirigidas  # colisionador en c
    assert ("b", "c") in dirigidas                               # R3
    assert frozenset(("b", "k")) in no_dirigidas and frozenset(("b", "l")) in no_dirigidas


def test_regla_de_meek_r2():
    # p -> a <- q fija a -> ... : con a -> b -> c dirigidas y a - c, R2 da a -> c.
    # Se construye con dos colisionadores: x -> a <- y  y  a -> b por R1, b -> c por R1.
    adj = {"x": {"a"}, "y": {"a"}, "a": {"x", "y", "b", "c"}, "b": {"a", "c"}, "c": {"a", "b"}}
    sep = {frozenset(("x", "y")): set(), frozenset(("x", "b")): {"a"}, frozenset(("y", "b")): {"a"},
           frozenset(("x", "c")): {"a"}, frozenset(("y", "c")): {"a"}}
    dirigidas, _ = orient_cpdag(adj, sep)
    assert ("x", "a") in dirigidas and ("y", "a") in dirigidas
    assert ("a", "b") in dirigidas and ("a", "c") in dirigidas   # R1
    grafo = nx.DiGraph(sorted(dirigidas))
    assert nx.is_directed_acyclic_graph(grafo)


def test_busqueda_aleatoria_es_reproducible(cadena):
    score = GaussianBICScore(cadena)
    a = random_search_baseline(score, list(cadena.columns), seed=3, n_orders=5)
    b = random_search_baseline(score, list(cadena.columns), seed=3, n_orders=5)
    assert set(a.edges()) == set(b.edges())


def test_mas_presupuesto_no_empeora_la_busqueda_aleatoria(cadena):
    nodos = list(cadena.columns)

    def bic(n_orders):
        score = GaussianBICScore(cadena)
        g = random_search_baseline(score, nodos, seed=1, n_orders=n_orders)
        return score.graph_score({n: sorted(g.predecessors(n)) for n in nodos})

    assert bic(20) >= bic(1) - 1e-6
