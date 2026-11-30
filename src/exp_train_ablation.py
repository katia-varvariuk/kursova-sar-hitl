"""Абляція розкладу навчання на одному наборі (350 знімків SARD з АМН, random, seed 0).

Чому нове навчання (nbs=8, 600 ітерацій) гірше за старе: кроки оптимізатора чи мозаїка.
  python src/exp_train_ablation.py
Готові варіанти пропускаються (logs/al/train_ablation.jsonl).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from al_loop import eval_fixed, load_split

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / "data/processed/sard"
LOG = ROOT / "logs/al/train_ablation.jsonl"
OUT = ROOT / "reports/tables/train_ablation.csv"

# назва: (epochs, nbs, close_mosaic, інші параметри)
VARIANTS = {
    "old_e15_nbs64_cm10": (15, 64, 10, {}),
    "new_e14_nbs8_cm1": (14, 8, 1, {}),
    "e15_nbs8_cm10": (15, 8, 10, {}),
    "e14_nbs8_nomosaic": (14, 8, 14, {}),
    "e30_nbs8_cm20": (30, 8, 20, {}),
    "e14_nbs8_mosaic_scale02": (14, 8, 1, {"scale": 0.2}),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="q2_sard_random_seed0")
    ap.add_argument("--round", type=int, default=6)
    ap.add_argument("--init", default=str(ROOT / "models/yolo11n_c2a.pt"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()

    work = ROOT / "data/work/al" / a.run
    data_yaml = work / f"data_r{a.round}.yaml"
    coco, paths = load_split(SARD / "test.json", SARD / "images")
    done = set()
    if LOG.exists():
        done = {(r["variant"], r["seed"], r["init"]) for r in map(json.loads, LOG.read_text(encoding="utf-8").splitlines())}
    init_tag = Path(a.init).stem
    for name, (ep, nbs, cm, extra) in VARIANTS.items():
        if a.only and name not in a.only:
            continue
        for seed in a.seeds:
            if (name, seed, init_tag) in done:
                continue
            model = YOLO(a.init)
            model.train(data=str(data_yaml), epochs=ep, nbs=nbs, close_mosaic=cm, imgsz=640, batch=8, workers=2,
                        seed=seed, deterministic=True, val=False, plots=False, verbose=False,
                        project=str(ROOT / "data/work/ablation"), name=f"{init_tag}_{name}_s{seed}",
                        exist_ok=True, **extra)
            det = YOLO(Path(model.trainer.save_dir) / "weights" / "last.pt")
            m = eval_fixed(det, coco, SARD / "test.json", paths, 640)
            rec = {"variant": name, "seed": seed, "init": init_tag, "epochs": ep, "nbs": nbs,
                   "close_mosaic": cm, **extra, **m}
            print(rec, flush=True)
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
