"""Pruebas de la carga de la red y de la codificación ordinal."""

from causal_ga_dml.data import load_true_dag, ordered_states, simulate, state_codes


def test_escala_ordenada_sigue_el_orden_natural():
    assert ordered_states(["HIGH", "LOW", "NORMAL"]) == ["LOW", "NORMAL", "HIGH"]
    assert ordered_states(["NORMAL", "ZERO", "HIGH", "LOW"]) == ["ZERO", "LOW", "NORMAL", "HIGH"]


def test_logicas_y_nominales():
    assert ordered_states(["TRUE", "FALSE"]) == ["FALSE", "TRUE"]
    nominal = ["NORMAL", "ESOPHAGEAL", "ONESIDED"]
    assert ordered_states(nominal) == nominal  # se respeta el orden declarado


def test_codigos_de_tratamiento_y_resultado():
    codes = state_codes(load_true_dag("alarm").graph["pgmpy_model"])
    for variable in ("CO", "BP", "HR", "STROKEVOLUME", "TPR"):
        assert codes[variable] == {"LOW": 0, "NORMAL": 1, "HIGH": 2}
    assert codes["CATECHOL"] == {"NORMAL": 0, "HIGH": 1}


def test_la_muestra_es_entera_y_sin_faltantes():
    data, _ = simulate("alarm", 400, seed=3)
    assert data.shape == (400, 37)
    assert not data.isna().any().any()
    assert (data == data.round()).all().all()
    assert set(data["CO"].unique()) <= {0.0, 1.0, 2.0}
