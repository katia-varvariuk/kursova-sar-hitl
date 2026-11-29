"""Переоцінка моделей циклу АМН за одним фіксованим порогом (conf=0.25), як у baselines.py.
val() бере поріг з максимумом F1 на самому тесті, і для кожної моделі він свій.

  python src/reeval_al.py --prefix q2_sard            # усі раунди, з продовженням
  python src/reeval_al.py --prefix q2_sard --final-only
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from exp_sahi import CONF_LOW, IOU_NMS, evaluate

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data/processed/sard/test.json"
IMAGES = ROOT / "data/processed/sard/images"
WORK = ROOT / "data/work/al"
LOG = ROOT / "logs/al"


def predict(weights: Path, coco: dict) -> list[dict]:
    from ultralytics import YOLO
    det = YOLO(str(weights))
    out = []
    ims = coco["images"]
    for k in range(0, len(ims), 32):
        part = ims[k:k + 32]
        rs = det.predict([str(IMAGES / im["file_name"]) for im in part], conf=CONF_LOW, iou=IOU_NMS,
                         max_det=300, imgsz=640, verbose=False)
        for im, r in zip(part, rs):
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                out.append({"image_id": im["id"], "category_id": 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return out


def run(prefix: str, final_only: bool) -> pd.DataFrame:
    coco = json.loads(TEST.read_text(encoding="utf-8"))
    rows = []
    for d in sorted(WORK.glob(f"{prefix}_*_seed*")):
        m = re.match(rf"{re.escape(prefix)}_(.+)_seed(\d+)$", d.name)
        if not m:
            continue
        strategy, seed = m.group(1), int(m.group(2))
        log = LOG / f"fixed_{d.name}.jsonl"
        done = {}
        if log.exists():
            for l in log.read_text(encoding="utf-8").splitlines():
                x = json.loads(l)
                done[x["round"]] = x
        rounds = sorted(int(p.name[1:]) for p in (d / "runs").glob("r[0-9]*") if p.name[1:].isdigit()
                        and (p / "weights/last.pt").exists())
        if final_only:
            rounds = rounds[-1:]
        for r in rounds:
            if r not in done:
                res = evaluate(coco, TEST, predict(d / f"runs/r{r}/weights/last.pt", coco))
                done[r] = {"round": r, **{k: res[k] for k in ("AP50", "AP50_95", "recall", "precision")}}
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(done[r]) + "\n")
                print(d.name, done[r], flush=True)
            rows.append({"strategy": strategy, "seed": seed, **done[r]})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, prefix: str) -> None:
    from scipy.stats import wilcoxon
    last = df[df["round"] == df.groupby(["strategy", "seed"])["round"].transform("max")]
    s = last.groupby("strategy").agg(n_seeds=("seed", "nunique"),
                                     recall_conf025=("recall", "mean"), recall_std=("recall", "std"),
                                     precision_conf025=("precision", "mean"),
                                     AP50=("AP50", "mean"), AP50_std=("AP50", "std")).reset_index()
    if df["round"].nunique() > 1:
        alc = df.groupby(["strategy", "seed"])["recall"].mean().groupby("strategy").mean()
        s["recall_alc"] = s["strategy"].map(alc)
    rnd = last[last.strategy == "random"].set_index("seed")
    for st in s.strategy:
        if st == "random":
            continue
        o = last[last.strategy == st].set_index("seed")
        common = sorted(set(rnd.index) & set(o.index))
        if len(common) >= 2:
            for k in ("recall", "AP50"):
                diff = o.loc[common, k] - rnd.loc[common, k]
                s.loc[s.strategy == st, f"{k}_vs_random"] = diff.mean()
                if len(common) >= 5 and (diff != 0).any():
                    s.loc[s.strategy == st, f"{k}_wilcoxon_p"] = wilcoxon(diff).pvalue
    out = ROOT / "reports/tables" / f"al_fixed_conf_{prefix}.csv"
    s.to_csv(out, index=False)
    print(s.round(4).to_string(index=False))
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="q2_sard")
    ap.add_argument("--final-only", action="store_true")
    a = ap.parse_args()
    summarize(run(a.prefix, a.final_only), a.prefix)


if __name__ == "__main__":
    main()
