"""Порівняння стратегій АН: якість, людський час, машинний час і пам'ять.

  python src/analyze_strategies.py --tag q2_sard --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cost_model
from analyze import q2_costs
from strategies import STRATEGIES

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "reports/tables", ROOT / "reports/figures"
LABELS = {"random": "випадковий", "uncertainty": "сер. ентропія", "entropy_sum": "сума ентропій",
          "coreset": "core-set", "hybrid": "гібрид", "tta": "TTA-стабільність"}


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def load(tag: str, strategy: str, seed: int, n_rounds: int) -> dict | None:
    base = f"{tag}_{strategy}_seed{seed}"
    rounds = [r for r in jl(ROOT / "logs/al" / f"rounds_{base}.jsonl") if r["round"] != "init"]
    if len(rounds) < n_rounds + 1:
        return None
    return {"rounds": rounds, "preann": jl(ROOT / "logs/al" / f"preann_{base}.jsonl"),
            "oracle": jl(ROOT / "logs/al" / f"oracle_{base}.jsonl")}


def alc(x: np.ndarray, y: np.ndarray) -> float:
    """Нормована площа під кривою навчання (area under learning curve)."""
    return float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 else float(y[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q2_sard")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--dataset", default="sard")
    a = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    cm = cost_model.load()
    bench = {r["strategy"]: r for r in json.loads(
        (ROOT / "logs/al/bench_strategies.json").read_text())["rows"]} \
        if (ROOT / "logs/al/bench_strategies.json").exists() else {}

    rows, curves = [], {}
    for st in STRATEGIES:
        runs = {s: r for s in a.seeds if (r := load(a.tag, st, s, a.rounds))}
        if not runs:
            print(f"немає повних прогонів: {st}")
            continue
        q = np.array([[r["n_queries"] for r in run["rounds"]] for run in runs.values()])
        rec = np.array([[r["test_recall"] for r in run["rounds"]] for run in runs.values()])
        m50 = np.array([[r["test_mAP50"] for r in run["rounds"]] for run in runs.values()])
        hours = np.array([q2_costs(run, cm, a.dataset)["preann_h"] for run in runs.values()])
        sel_s = [r.get("select_seconds") for run in runs.values() for r in run["rounds"]
                 if r.get("select_seconds") is not None]
        train_s = [r.get("train_seconds") for run in runs.values() for r in run["rounds"]
                   if r.get("train_seconds") is not None]
        vram = [r.get(k) for run in runs.values() for r in run["rounds"]
                for k in ("select_vram_peak_mb", "train_vram_peak_mb") if r.get(k) is not None]
        curves[st] = (q.mean(0), rec.mean(0), rec.std(0))
        b = bench.get(st, {})
        rows.append({
            "strategy": st, "n_seeds": len(runs),
            "recall_final": rec[:, -1].mean(), "recall_final_std": rec[:, -1].std(),
            "mAP50_final": m50[:, -1].mean(), "mAP50_final_std": m50[:, -1].std(),
            "recall_alc": float(np.mean([alc(x, y) for x, y in zip(q, rec)])),
            "human_hours_preann": hours[:, -1].mean(),
            "select_s_per_round": float(np.mean(sel_s)) if sel_s else np.nan,
            "train_s_per_round": float(np.mean(train_s)) if train_s else np.nan,
            "vram_peak_mb": float(np.max(vram)) if vram else np.nan,
            "bench_select_s": b.get("select_seconds", np.nan),
            "bench_ram_delta_mb": b.get("select_ram_delta_mb", np.nan),
            "bench_vram_peak_mb": b.get("select_vram_peak_mb", np.nan),
            "per_seed_recall": [round(float(v), 4) for v in rec[:, -1]],
        })
    if not rows:
        return
    df = pd.DataFrame(rows)
    if "random" in curves:
        base = df.set_index("strategy").loc["random"]
        df["recall_vs_random"] = df["recall_final"] - base["recall_final"]
    df.to_csv(TAB / "al_strategies.csv", index=False)
    print(df.drop(columns=["per_seed_recall"]).round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for k, (st, (x, y, sd)) in enumerate(curves.items()):
        ax.fill_between(x, y - sd, y + sd, color=f"C{k}", alpha=0.12, linewidth=0)
        ax.plot(x, y, marker="o", ms=4, color=f"C{k}", label=LABELS.get(st, st))
    ax.set_xlabel("розмічених зображень (запитів до оракула)")
    ax.set_ylabel("recall на тесті SARD")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "al_strategies_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sec = df["bench_select_s"].fillna(df["select_s_per_round"])
    for k, r in df.iterrows():
        ax.scatter(sec[k], r["recall_final"], s=40 + (r["bench_vram_peak_mb"] if np.isfinite(
            r["bench_vram_peak_mb"]) else 100) / 5, color=f"C{k}", alpha=0.8)
        ax.errorbar(sec[k], r["recall_final"], yerr=r["recall_final_std"], color=f"C{k}", alpha=0.6)
        ax.annotate(LABELS.get(r["strategy"], r["strategy"]), (sec[k], r["recall_final"]),
                    fontsize=8, xytext=(6, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("час одного відбору на всьому пулі, с (лог. шкала; розмір точки — VRAM)")
    ax.set_ylabel("recall після останнього раунду")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "al_strategies_tradeoff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
