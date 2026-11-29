"""Замір ресурсів відбору: кожна стратегія один раз на всьому пулі SARD однією моделлю.

  python src/bench_strategies.py --repeats 3
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from strategies import STRATEGIES, select

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "models/yolo11n_c2a.pt")
    ap.add_argument("--pool-json", type=Path, default=ROOT / "data/processed/sard/pool.json")
    ap.add_argument("--images", type=Path, default=ROOT / "data/processed/sard/images")
    ap.add_argument("--strategy", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--n-labeled", type=int, default=300)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--candidates", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "logs/al/bench_strategies.json")
    a = ap.parse_args()
    pool = json.loads(a.pool_json.read_text(encoding="utf-8"))
    paths = {im["id"]: a.images / im["file_name"] for im in pool["images"]}
    ids = sorted(paths)
    labeled = random.Random(0).sample(ids, a.n_labeled)
    unlabeled = [i for i in ids if i not in set(labeled)]
    model = YOLO(str(a.weights))
    select("random", model, unlabeled, labeled, paths, 4)   # прогрів CUDA
    rows = []
    for st in a.strategy:
        runs = [select(st, model, unlabeled, labeled, paths, a.k, rng=random.Random(r),
                       candidates=a.candidates).info for r in range(a.repeats)]
        row = {"strategy": st, "n_candidates": runs[0]["n_candidates"], "k": a.k}
        for key in ("select_seconds", "select_ram_peak_mb", "select_ram_delta_mb", "select_vram_peak_mb"):
            v = [r[key] for r in runs]
            row[key] = float(np.median(v))
        rows.append(row)
        print(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"weights": str(a.weights), "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
