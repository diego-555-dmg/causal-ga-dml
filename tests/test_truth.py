"""Pruebas del valor exacto del efecto en la red de referencia."""

import pytest

from causal_ga_dml.truth import exact_effects


def test_efecto_exacto_de_co_sobre_bp():
    e = exact_effects("alarm", "CO", "BP")
    assert e["conjunto_ajuste"] == ["HR", "STROKEVOLUME"]
    assert e["ajustado"] == pytest.approx(0.507, abs=1e-3)
    assert e["sin_ajuste"] == pytest.approx(0.433, abs=1e-3)


def test_el_efecto_es_monotono_en_la_escala_natural():
    medias = exact_effects("alarm", "CO", "BP")["media_do"]
    assert list(medias) == ["LOW", "NORMAL", "HIGH"]
    assert medias["LOW"] < medias["NORMAL"] < medias["HIGH"]
