"""Вибір стартової моделі за перших 3 раундів АМН на валідації SARD (random, 3 сіди).

Перемагає варіант з найвищою середньою AP50 за раундами (найшвидша крива). Якщо відрив від A
в межах розкиду сідів, береться найпростіший — A (COCO).
  python src/choose_start.py
Вихід: reports/tables/start_curves_val.csv, start_choice_val.csv, data/work/start_choice.txt (шлях до ваг)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {"A_coco": "yolo11n.pt", "B_c2a": "models/yolo11n_c2a.pt", "C_c2a_scaled": "models/yolo11n_c2a_scaled.pt"}
TAGS = {"A_coco": "coco", "B_c2a": "c2a", "C_c2a_scaled": "c2ascaled"}


def plot_curves(d: pd.DataFrame, sfx: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"A_coco": "A – COCO", "B_c2a": "B – після C2A", "C_c2a_scaled": "C – C2A під масштаб"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in zip(axes, ["AP50", "recall_c025"], ["AP50", "Recall (conf = 0,25)"]):
        for var, g in d.groupby("variant"):
            m = g.groupby("n_labeled")[col].agg(["mean", "std"]).reset_index()
            ax.plot(m["n_labeled"], m["mean"], marker="o", label=names.get(var, var))
            ax.fill_between(m["n_labeled"], m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), alpha=0.15)
        ax.set_xlabel("Розмічено тайлів SARD"); ax.set_title(title); ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    out = ROOT / f"reports/figures/start_curves_val{sfx}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", dpi=200); fig.savefig(f"{out}.svg")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="v", help="v — ноутбук, kv — Kaggle")
    a = ap.parse_args()
    sfx = "" if a.prefix == "v" else f"_{a.prefix}"
    rows = []
    for var, tag in TAGS.items():
        for f in sorted((ROOT / "logs/al").glob(f"rounds_{a.prefix}_{tag}_random_seed*.jsonl")):
            seed = int(f.stem.rsplit("seed", 1)[1])
            for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
                if isinstance(r.get("round"), int):
                    rows.append({"variant": var, "seed": seed, "round": r["round"], "n_labeled": r["n_labeled"],
                                 "recall_c025": r["test_recall_c025"], "AP50": r["test_AP50_coco"]})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / f"reports/tables/start_curves_val{sfx}.csv", index=False)
    per_seed = d.groupby(["variant", "seed"])[["AP50", "recall_c025"]].mean().reset_index()
    s = per_seed.groupby("variant").agg(AP50_mean=("AP50", "mean"), AP50_std=("AP50", "std"),
                                        recall_mean=("recall_c025", "mean"), seeds=("seed", "nunique"))
    last = d[d["round"] == d["round"].max()].groupby("variant")[["AP50", "recall_c025"]].mean()
    s = s.join(last.rename(columns={"AP50": "AP50_last_round", "recall_c025": "recall_last_round"})).round(4)
    best = s["AP50_mean"].idxmax()
    choice = best
    if best != "A_coco" and "A_coco" in s.index:
        gap = s.loc[best, "AP50_mean"] - s.loc["A_coco", "AP50_mean"]
        if gap <= max(s.loc[best, "AP50_std"], s.loc["A_coco", "AP50_std"]):
            choice = "A_coco"          # різниця в межах розкиду сідів
    s["chosen"] = s.index == choice
    s.to_csv(ROOT / f"reports/tables/start_choice_val{sfx}.csv")
    print(s.to_string())
    print("обрано:", choice, WEIGHTS[choice])
    plot_curves(d, sfx)
    (ROOT / "data/work").mkdir(parents=True, exist_ok=True)
    (ROOT / f"data/work/start_choice{sfx}.txt").write_text(f"{choice}\n{WEIGHTS[choice]}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
