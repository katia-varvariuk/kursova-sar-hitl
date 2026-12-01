"""Підсумок фінальних прогонів (старт C, тест SARD): стратегії АМН і анотатори в циклі.

  python src/final_summary.py
Вихід: reports/tables/final_strategies.csv, final_annotators.csv,
       reports/figures/final_strategies.png/svg, final_annotators.png/svg
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
LOGS, TAB, FIG = ROOT / "logs/al", ROOT / "reports/tables", ROOT / "reports/figures"
NAMES = {"random": "random", "uncertainty": "uncertainty", "entropy_sum": "entropy_sum", "coreset": "coreset",
         "badge": "BADGE", "hybrid": "hybrid", "tta": "TTA"}
LABELS = {"oracle": "ідеальний розмітник", "single": "один анотатор", "majority": "більшість із 3",
          "ds_expert": "Давід–Скін + експерт"}


def load(pattern: str) -> pd.DataFrame:
    rows = []
    for f in sorted(LOGS.glob(pattern)):
        m = re.match(r"rounds_(k?fin|ann_(?:single|majority|ds_expert))_(\w+)_seed(\d+)\.jsonl", f.name)
        if not m:
            continue
        tag, strat, seed = m.groups()
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if isinstance(r.get("round"), int) and "test_AP50_coco" in r:
                rows.append({"tag": tag, "strategy": strat, "seed": int(seed), **r})
    return pd.DataFrame(rows)


def mean_std(g: pd.Series) -> str:
    return f"{g.mean():.3f} ± {g.std(ddof=1):.3f}" if len(g) > 1 else f"{g.mean():.3f}"


def plot(d: pd.DataFrame, key: str, names: dict, out: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, t in zip(axes, ["test_AP50_coco", "test_recall_c025"], ["AP50", "Recall (conf = 0,25)"]):
        for k, g in d.groupby(key, sort=False):
            m = g.groupby("n_labeled")[col].agg(["mean", "std", "count"]).reset_index()
            ax.plot(m["n_labeled"], m["mean"], marker="o", label=f"{names.get(k, k)} ({g['seed'].nunique()})")
            ax.fill_between(m["n_labeled"], m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), alpha=0.12)
        ax.set_xlabel("Розмічено тайлів SARD"); ax.set_title(t); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, title=title, title_fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{out}.png", dpi=200); fig.savefig(FIG / f"{out}.svg")


def strategies() -> None:
    d = load("rounds_*fin_*_seed*.jsonl")
    if d.empty:
        return
    # повні прогони — 7 раундів; для неповних беремо лише завершені раунди
    rows = []
    for s, g in d.groupby("strategy", sort=False):
        r_cmp = int(g["round"].max())                             # останній раунд; лише сіди, що до нього дійшли
        at = g[g["round"] == r_cmp]
        r2 = g[g["round"] == 2]                                   # 150 тайлів — спільна точка для всіх стратегій
        row = {"strategy": NAMES.get(s, s), "seeds": int(at["seed"].nunique()), "round": r_cmp,
               "n_labeled": int(at["n_labeled"].iloc[0]),
               "AP50": mean_std(at["test_AP50_coco"]), "recall": mean_std(at["test_recall_c025"]),
               "AP50_150": mean_std(r2["test_AP50_coco"]) if len(r2) else "", "seeds_150": int(r2["seed"].nunique()),
               "AP50_mean": at["test_AP50_coco"].mean(), "p_vs_random_AP50": np.nan}
        rnd = d[(d["strategy"] == "random") & (d["round"] == r_cmp)].set_index("seed")["test_AP50_coco"]
        cur = at.set_index("seed")["test_AP50_coco"]
        common = sorted(set(rnd.index) & set(cur.index))
        if s != "random" and len(common) >= 3:
            diff = cur[common] - rnd[common]
            row["p_vs_random_AP50"] = round(float(wilcoxon(diff).pvalue), 4) if diff.abs().sum() else 1.0
            row["diff_vs_random_AP50"] = round(float(diff.mean()), 4)
            row["paired_seeds"] = len(common)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("AP50_mean", ascending=False)
    TAB.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB / "final_strategies.csv", index=False)
    print(t.to_string(index=False))
    plot(d, "strategy", NAMES, "final_strategies", "стратегія (сідів)")


def annotators() -> None:
    a = load("rounds_ann_*_seed*.jsonl")
    if a.empty:
        return
    a["labels"] = a["tag"].str.replace("ann_", "", regex=False)
    o = load("rounds_fin_random_seed*.jsonl")
    o = o[o["seed"].isin(a["seed"].unique()) & (o["round"] <= a["round"].max())].assign(labels="oracle")
    d = pd.concat([o, a], ignore_index=True)
    rows = []
    for lab, g in d.groupby("labels", sort=False):
        for r, gr in g.groupby("round"):
            row = {"labels": LABELS.get(lab, lab), "round": r, "n_labeled": int(gr["n_labeled"].iloc[0]),
                   "seeds": int(gr["seed"].nunique()), "AP50": mean_std(gr["test_AP50_coco"]),
                   "recall": mean_std(gr["test_recall_c025"])}
            if "label_f1" in gr:
                row["label_f1"] = round(float(gr["label_f1"].mean()), 3)
                for c in ("cost_annotator_boxes", "cost_expert_items"):
                    row[c] = round(float(gr[c].mean()), 1)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "final_annotators.csv", index=False)
    print(t.to_string(index=False))
    order = {k: i for i, k in enumerate(LABELS)}
    d = d.sort_values("labels", key=lambda s: s.map(order))
    plot(d, "labels", LABELS, "final_annotators", "хто розмічає (сідів)")


def _alc(g: pd.DataFrame, hi: int) -> float:
    """Нормована площа під кривою AP50 від 50 до hi тайлів (NaN, якщо прогін не дійшов до hi)."""
    g = g[g["n_labeled"] <= hi].sort_values("n_labeled")
    x, y = g["n_labeled"].to_numpy(), g["test_AP50_coco"].to_numpy()
    return float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] >= hi else np.nan


def alc_and_selection() -> None:
    """ALC за AP50 і склад обраних тайлів (частка порожніх, людей на тайл) за перші 100 запитів."""
    d = load("rounds_fin_*_seed*.jsonl")
    d = d[d["tag"] == "fin"]
    sel = []
    for f in LOGS.glob("oracle_fin_*_seed*.jsonl"):
        m = re.match(r"oracle_fin_(\w+)_seed(\d+)\.jsonl", f.name)
        if not m:
            continue
        q = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
        q = sorted((r for r in q if not r["strategy"].endswith(":init")), key=lambda r: r["query_idx"])[:100]
        if len(q) == 100:
            n = np.array([r["n_true_boxes"] for r in q])
            sel.append({"strategy": m.group(1), "seed": int(m.group(2)), "empty": (n == 0).mean(), "people": n.mean()})
    sel = pd.DataFrame(sel)
    rows = []
    for s, g in d.groupby("strategy"):
        a150 = g.groupby("seed").apply(lambda x: _alc(x, 150)).dropna()
        a350 = g.groupby("seed").apply(lambda x: _alc(x, 350)).dropna()
        sg = sel[sel["strategy"] == s]
        rows.append({"strategy": NAMES.get(s, s), "seeds_150": len(a150), "ALC_150": mean_std(a150),
                     "ALC_150_mean": a150.mean(), "seeds_350": len(a350), "ALC_350": mean_std(a350) if len(a350) else "",
                     "empty_share": round(float(sg["empty"].mean()), 3) if len(sg) else np.nan,
                     "people_per_tile": round(float(sg["people"].mean()), 2) if len(sg) else np.nan})
    t = pd.DataFrame(rows).sort_values("ALC_150_mean", ascending=False)
    t.to_csv(TAB / "final_alc.csv", index=False)
    print(t.to_string(index=False))


def budget_units() -> None:
    """Криві AP50 у трьох одиницях бюджету: тайли, рамки (люди), людський час за configs/cost_model.json.
    Порівняння з random за тих самих рамок/часу: інтерполяція кривої random кожного сіду (вона довша, до 350 тайлів)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = json.loads((ROOT / "configs/cost_model.json").read_text(encoding="utf-8"))
    c, ci = cm["coef"], cm["ci95"]
    t0, b = c["t0_sard"], c["b_added"]                       # ручна розмітка: сталий час тайла + час на рамку
    d = load("rounds_fin_*_seed*.jsonl")
    d = d[d["tag"] == "fin"][["strategy", "seed", "n_labeled", "test_AP50_coco"]]
    cum = []
    for f in LOGS.glob("oracle_fin_*_seed*.jsonl"):
        m = re.match(r"oracle_fin_(\w+)_seed(\d+)\.jsonl", f.name)
        if not m:
            continue
        q = sorted((json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()), key=lambda r: r["query_idx"])
        n = np.cumsum([r["n_true_boxes"] for r in q])
        for k in range(50, len(q) + 1, 50):
            cum.append({"strategy": m.group(1), "seed": int(m.group(2)), "n_labeled": k,
                        "boxes": int(n[k - 1]), "hours": (k * t0 + n[k - 1] * b) / 3600})
    d = d.merge(pd.DataFrame(cum), on=["strategy", "seed", "n_labeled"])
    far = d.groupby(["strategy", "seed"])["n_labeled"].transform("max")   # лише сіди, що дійшли до кінця стратегії
    d = d[far == d.groupby("strategy")["n_labeled"].transform("max")]
    rnd = d[d["strategy"] == "random"]
    rows = []
    for s, g in d.groupby("strategy"):
        last = g[g["n_labeled"] == 150]
        if last.empty:
            continue
        row = {"strategy": NAMES.get(s, s), "seeds": last["seed"].nunique(), "AP50_150": last["test_AP50_coco"].mean(),
               "boxes_150": last["boxes"].mean(), "hours_150": last["hours"].mean()}
        for u in ("n_labeled", "boxes", "hours"):            # AP50 random за того самого бюджету в одиниці u
            x = row["boxes_150"] if u == "boxes" else row["hours_150"] if u == "hours" else 150
            r = [np.interp(x, gr[u], gr["test_AP50_coco"], right=np.nan) for _, gr in rnd.groupby("seed")]
            r = [v for v in r if not np.isnan(v)]
            row[f"random_at_{u}"] = mean_std(pd.Series(r)) if r else ""
            row[f"diff_{u}"] = round(row["AP50_150"] - float(np.mean(r)), 3) if r else np.nan
        # чутливість до моделі витрат: краї 95 % ДІ коефіцієнтів (4 комбінації)
        diffs = []
        for tt in ci["t0_sard"]:
            for bb in ci["b_added"]:
                h = lambda gg: (gg["n_labeled"] * tt + gg["boxes"] * bb) / 3600
                x = float(h(last).mean())
                r = [np.interp(x, h(gr), gr["test_AP50_coco"], right=np.nan) for _, gr in rnd.groupby("seed")]
                r = [v for v in r if not np.isnan(v)]
                if r:
                    diffs.append(row["AP50_150"] - float(np.mean(r)))
        row["diff_hours_min"], row["diff_hours_max"] = (min(diffs), max(diffs)) if diffs else (np.nan, np.nan)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("AP50_150", ascending=False).round(3)
    t.to_csv(TAB / "final_budget_units.csv", index=False)
    print(t.to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for ax, u, lab in zip(axes, ["n_labeled", "boxes", "hours"],
                          ["Розмічено тайлів", "Розмічено людей (рамок)", "Людський час, год (модель витрат)"]):
        for s, g in d.groupby("strategy"):
            m = g.groupby("n_labeled")[[u, "test_AP50_coco"]].mean()
            ax.plot(m[u], m["test_AP50_coco"], marker="o", ms=4, label=f"{NAMES.get(s, s)} ({g['seed'].nunique()})")
        ax.set_xlabel(lab); ax.grid(alpha=0.3)
    axes[0].set_ylabel("AP50 (тест SARD)"); axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "final_budget_units.png", dpi=200); fig.savefig(FIG / "final_budget_units.svg")


if __name__ == "__main__":
    strategies()
    annotators()
    alc_and_selection()
    budget_units()
