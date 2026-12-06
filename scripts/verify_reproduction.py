#!/usr/bin/env python3
"""Comprueba que esta máquina reproduce los resultados publicados.

Vuelve a ejecutar las primeras réplicas y las compara, campo por campo, con las
guardadas en ``results/replicas/``. Los tiempos de ejecución se excluyen.

    python scripts/verify_reproduction.py            # 3 réplicas (~30 s)
    python scripts/verify_reproduction.py --reps 30  # todas
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from causal_ga_dml.config import load_config          # noqa: E402
from causal_ga_dml.experiment import run_single       # noqa: E402
from causal_ga_dml.seeds import seed_sequence         # noqa: E402

TIMING_KEYS = {"segundos", "segundos_totales"}


def flatten(obj, prefix=""):
    out = {}
    for key, value in obj.items():
        if key in TIMING_KEYS or key.startswith("_"):
            continue
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = value
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "multiseed.yaml"))
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = seed_sequence(config.seed, config.n_replications)
    store = ROOT / config.output_dir / "replicas"
    failures = 0

    for i, seed in enumerate(seeds[: args.reps], start=1):
        target = store / f"replica_{i:03d}_seed{seed}.json"
        if not target.exists():
            print(f"réplica {i}: falta {target.name}")
            failures += 1
            continue
        published = flatten(json.loads(target.read_text(encoding="utf-8")))
        mine = flatten(json.loads(json.dumps(run_single(config, seed, verbose=False),
                                             default=str)))
        diff = sorted(k for k in published if published[k] != mine.get(k))
        if diff:
            failures += 1
            print(f"réplica {i} (semilla {seed}): {len(diff)} campos distintos, p. ej. {diff[:3]}")
        else:
            print(f"réplica {i} (semilla {seed}): idéntica ({len(published)} campos)")

    if failures:
        print(f"\n[DIFERENCIAS] {failures} de {args.reps} réplicas no coinciden. "
              "Revise las versiones de las librerías (requirements.txt).")
        return 1
    print(f"\n[OK] Las {args.reps} réplicas coinciden con las publicadas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
