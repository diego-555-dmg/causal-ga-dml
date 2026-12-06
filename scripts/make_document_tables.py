#!/usr/bin/env python3
"""Reconstruye las tablas del artículo a partir de los resultados del experimento.

Escribe en ``results/tablas_articulo/`` un CSV por cada tabla del artículo
(Tablas 1, 2 y 3), más los hiperparámetros, el entorno de ejecución y la
sensibilidad del PC al desempate de las aristas no orientadas.

    python scripts/make_document_tables.py --config configs/multiseed.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from causal_ga_dml.config import load_config  # noqa: E402

NOMBRES = {"AG": "Algoritmo genético", "Hill-Climbing": "Hill-Climbing (BIC)",
           "PC": "PC (Fisher-z)", "Búsqueda aleatoria": "Búsqueda aleatoria"}


def ms(bloque: dict, decimales: int = 3) -> str:
    """Formatea 'media ± desviación' con coma decimal, al estilo del artículo."""
    m = f"{bloque['media']:.{decimales}f}".replace(".", ",").replace("-", "−")
    d = f"{bloque['de']:.{decimales}f}".replace(".", ",")
    return f"{m} ± {d}"


def coma(x: float, decimales: int = 3) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def tabla1(resumen: dict) -> pd.DataFrame:
    filas = []
    for m, bloque in resumen["por_metodo"].items():
        e = bloque["estructura"]
        filas.append({
            "Método": NOMBRES.get(m, m),
            "F1 esqueleto": ms(e["f1_esqueleto"]),
            "Recall esqueleto": ms(e["recall_esqueleto"]),
            "Precisión esqueleto": ms(e["precision_esqueleto"]),
            "F1 dirigido": ms(e["f1_dirigido"]),
            "SHD": ms(e["SHD"], 1),
        })
    return pd.DataFrame(filas)


def tabla2(resumen: dict) -> pd.DataFrame:
    filas = []
    for m, bloque in resumen["por_metodo"].items():
        filas.append({
            "Método": NOMBRES.get(m, m),
            "Cobertura de confusores": coma(bloque["cobertura_confusores"]["media"]),
            "Contaminación por descendientes":
                coma(bloque["tasa_contaminacion_descendientes"] * 100, 1) + " %",
            "|Sesgo| vs. oráculo": coma(bloque["sesgo_absoluto_vs_oraculo"]["media"], 4),
        })
    filas.append({
        "Método": "Sin ajuste",
        "Cobertura de confusores": "",
        "Contaminación por descendientes": "",
        "|Sesgo| vs. oráculo": coma(
            resumen["referencias"]["sesgo_absoluto_sin_ajuste_vs_oraculo"]["media"], 4),
    })
    return pd.DataFrame(filas)


def tabla3(resumen: dict) -> pd.DataFrame:
    pm, ref, rob = resumen["por_metodo"], resumen["referencias"], resumen["robustez"]
    exacto = resumen["efecto_exacto"]
    filas = [
        ("Valor exacto en la red, sin ajuste", coma(exacto["sin_ajuste"])),
        ("Valor exacto en la red, ajustado", coma(exacto["ajustado"])),
        ("Sin ajuste alguno", ms(ref["ATE_sin_ajuste"])),
        ("Ajuste con el DAG verdadero (oráculo)", ms(ref["ATE_dag_verdadero"])),
    ]
    filas += [(f"Ajuste con el DAG de: {NOMBRES.get(m, m)}", ms(b["ATE"])) for m, b in pm.items()]
    filas += [
        ("Refutador: causa común aleatoria", ms(rob["causa_comun_aleatoria"])),
        ("Refutador: tratamiento placebo", ms(rob["tratamiento_placebo"])),
        ("Refutador: submuestra al 80 %", ms(rob["submuestra_80"])),
    ]
    return pd.DataFrame(filas, columns=["Estimación o prueba", "ATE"])


def sensibilidad_pc(resumen: dict) -> pd.DataFrame:
    filas = []
    for etiqueta, b in (("PC, desempate alfabético (principal)", resumen["por_metodo"]["PC"]),
                        ("PC, desempate inverso", resumen["sensibilidad_pc"]["desempate_inverso"])):
        filas.append({
            "Variante": etiqueta,
            "F1 dirigido": ms(b["estructura"]["f1_dirigido"]),
            "SHD": ms(b["estructura"]["SHD"], 1),
            "Cobertura de confusores": coma(b["cobertura_confusores"]["media"]),
            "Contaminación por descendientes":
                coma(b["tasa_contaminacion_descendientes"] * 100, 1) + " %",
            "ATE": ms(b["ATE"]),
            "|Sesgo| vs. oráculo": coma(b["sesgo_absoluto_vs_oraculo"]["media"], 4),
        })
    return pd.DataFrame(filas)


def entorno_tabla(entorno: dict) -> pd.DataFrame:
    libs = entorno["librerias"]
    filas = [
        ("Sistema operativo", entorno["so"]),
        ("Arquitectura / núcleos lógicos", f"{entorno['arquitectura']} / {entorno['nucleos_logicos']}"),
        ("Python", f"{entorno['python']} ({entorno['implementation']})"),
        *[(nombre, version) for nombre, version in libs.items()],
    ]
    return pd.DataFrame(filas, columns=["Elemento", "Valor"])


def hiperparametros(config: dict) -> pd.DataFrame:
    ga, dml, data, score, base = (config["ga"], config["dml"], config["data"],
                                  config["score"], config["baselines"])
    filas = [
        ("Datos", "Red / observaciones", f"{data['network']} / {data['n_samples']}"),
        ("Datos", "Tratamiento / resultado", f"{data['treatment']} / {data['outcome']}"),
        ("Score", "Penalización BIC / regularización", f"{score['penalty']} / {score['ridge']}"),
        ("AG", "Población / generaciones", f"{ga['population_size']} / {ga['n_generations']}"),
        ("AG", "Grado de entrada máximo", ga["max_indegree"]),
        ("AG", "p. cruce / p. mutación", f"{ga['p_crossover']} / {ga['p_mutation']}"),
        ("AG", "Torneo / elitismo", f"{ga['tournament_size']} / {ga['elitism']}"),
        ("Double ML", "Particiones / árboles / profundidad",
         f"{dml['n_splits']} / {dml['n_estimators']} / {dml['max_depth']}"),
        ("PC", "alfa / condicionante máximo", f"{base['pc_alpha']} / {base['pc_max_cond_set']}"),
        ("Búsqueda aleatoria", "Ordenamientos evaluados",
         base["random_search_orders"] or ga["population_size"] * ga["n_generations"]),
        ("Diseño", "Réplicas / semilla maestra",
         f"{config['n_replications']} / {config['seed']}"),
    ]
    return pd.DataFrame(filas, columns=["Componente", "Parámetro", "Valor"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "multiseed.yaml"))
    parser.add_argument("--results", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = ROOT / config.output_dir
    path = Path(args.results) if args.results else results_dir / f"multiseed_{config.n_replications}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No encontré {path}. Ejecuta antes 'python scripts/run_multiseed.py --reps 30'.")

    data = json.loads(path.read_text(encoding="utf-8"))
    resumen, entorno = data["resumen"], data["entorno"]

    tablas = {
        "tabla1_recuperacion_estructural": tabla1(resumen),
        "tabla2_conjunto_ajuste": tabla2(resumen),
        "tabla3_efecto_y_robustez": tabla3(resumen),
        "sensibilidad_pc": sensibilidad_pc(resumen),
        "hiperparametros": hiperparametros(data["configuracion"]),
        "entorno": entorno_tabla(entorno),
    }

    salida = results_dir / "tablas_articulo"
    salida.mkdir(parents=True, exist_ok=True)
    for nombre, df in tablas.items():
        df.to_csv(salida / f"{nombre}.csv", index=False, encoding="utf-8")
        print("\n" + "=" * 78)
        print(nombre)
        print("=" * 78)
        print(df.to_string(index=False))

    print(f"\n[OK] {len(tablas)} tablas guardadas en: {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
