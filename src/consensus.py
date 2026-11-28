"""Обробка розбіжностей у розмітці кількох анотаторів.

Методи рішення по кластеру (див. agreement.cluster_all):
  union        — рамка є, якщо її поставив хоч один анотатор;
  majority     — більшість голосів (> n/2);
  dawid_skene  — EM-оцінка надійності (точності голосу) кожного анотатора,
                 рішення за апостеріорною ймовірністю p(об'єкт існує) > 0.5.
Координати рамки — середнє рамок кластера (зважене надійністю для dawid_skene, як у WBF).
Поза — зважене голосування.
Спірні кластери (p у смузі [lo, hi] або неодностайні для majority) можна передати експерту.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from agreement import Cluster, boxes_by_image, greedy_match
from oracle import iou_xywh

EPS = 1e-3


def dawid_skene_binary(clusters: list[Cluster], n: int, iters: int = 100,
                       smooth: float = 2.0) -> tuple[np.ndarray, dict]:
    """Модель Давіда–Скіна «одна монета» для «об'єкт існує / ні»: анотатор j голосує
    правильно з імовірністю acc_j незалежно від класу.

    Двомонетна версія (окремо чутливість і хибні спрацювання) для рамок не ідентифікується:
    кластери, де ніхто не поставив рамку, не спостерігаються, і EM вироджується. Згладжування
    smooth — апріорний Beta(smooth, smooth) на acc_j (MAP-EM), щоб уникнути acc = 0 або 1.
    Повертає (апостеріорні p по кластерах, {acc, prior})."""
    x = np.array([[1.0 if j in c.members else 0.0 for j in range(n)] for c in clusters])
    if len(x) == 0:
        return np.zeros(0), {"acc": [1.0] * n, "prior": 1.0}
    t = x.mean(1)  # старт — частка голосів
    for _ in range(iters):
        prior = np.clip(t.mean(), EPS, 1 - EPS)
        agree = t[:, None] * x + (1 - t)[:, None] * (1 - x)       # очікувана правильність голосу
        acc = np.clip((agree.sum(0) + smooth - 1) / (len(x) + 2 * smooth - 2), EPS, 1 - EPS)
        l1 = np.log(prior) + (x * np.log(acc) + (1 - x) * np.log(1 - acc)).sum(1)
        l0 = np.log(1 - prior) + ((1 - x) * np.log(acc) + x * np.log(1 - acc)).sum(1)
        t_new = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
        done = np.abs(t_new - t).max() < 1e-6
        t = t_new
        if done:
            break
    return t, {"acc": acc.tolist(), "prior": float(prior)}


def scores(clusters: list[Cluster], n: int, method: str) -> tuple[np.ndarray, dict | None]:
    votes = np.array([len(c.members) for c in clusters], dtype=float)
    if method == "union":
        return (votes >= 1).astype(float), None
    if method == "majority":
        return votes / n, None
    if method == "dawid_skene":
        return dawid_skene_binary(clusters, n)
    raise ValueError(method)


def _vote_pose(c: Cluster, w: dict[int, float]) -> str:
    cnt: Counter = Counter()
    for j, p in c.poses.items():
        if p != "unknown":
            cnt[p] += w[j]
    return cnt.most_common(1)[0][0] if cnt else "unknown"


def resolve(clusters: list[Cluster], n: int, method: str, band: tuple[float, float] | None = None,
            truth: dict | None = None) -> dict:
    """Фінальна розмітка за методом. band=(lo, hi): кластери з lo ≤ p ≤ hi -> експерт
    (симулюється еталоном truth: підтверджує й виправляє рамку або відкидає її).
    Повертає {"final": {image_id: [(xywh, pose, provenance)]}, "n_expert": ..., "model": ...}."""
    p, model = scores(clusters, n, method)
    if model is not None:
        acc = np.array(model["acc"])
        w = {j: float(np.log(acc[j] / (1 - acc[j])).clip(EPS)) for j in range(n)}  # вага голосу
    else:
        w = {j: 1.0 for j in range(n)}
    thr = 0.5
    final: dict[int, list] = {}
    expert_ids: list[int] = []
    for k, c in enumerate(clusters):
        if band is not None and truth is not None and band[0] <= p[k] <= band[1]:
            expert_ids.append(k)
            continue
        if p[k] > thr:
            final.setdefault(c.image_id, []).append((c.mean_box(w), _vote_pose(c, w), "consensus"))
    if truth is not None and expert_ids:
        tb = boxes_by_image(truth)
        taken: dict[int, set] = {}
        for k in expert_ids:
            c = clusters[k]
            boxes, poses = tb.get(c.image_id, (np.zeros((0, 4)), []))
            if not len(boxes):
                continue
            used = taken.setdefault(c.image_id, set())
            iou = iou_xywh(c.mean_box()[None], boxes)[0]
            iou[list(used)] = -1
            b = int(iou.argmax())
            if iou[b] >= 0.5:
                used.add(b)
                final.setdefault(c.image_id, []).append((boxes[b], poses[b], "expert"))
    return {"final": final, "n_expert": len(expert_ids), "scores": p, "model": model}


def evaluate_final(final: dict[int, list], truth: dict, thr: float = 0.5) -> dict:
    """Якість фінальної розмітки відносно еталону: P/R/F1 рамок, IoU, точність пози."""
    tb = boxes_by_image(truth)
    tp = n_pred = n_true = 0
    ious, pose_ok, pose_n = [], 0, 0
    for i, (boxes, poses) in tb.items():
        items = final.get(i, [])
        pb = np.array([b for b, _, _ in items], dtype=float).reshape(-1, 4)
        n_pred += len(pb)
        n_true += len(boxes)
        for a, b, v in greedy_match(pb, boxes, thr):
            tp += 1
            ious.append(v)
            if poses[b] != "unknown":
                pose_n += 1
                pose_ok += items[a][1] == poses[b]
    prec = tp / n_pred if n_pred else 1.0
    rec = tp / n_true if n_true else 1.0
    return {"precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "mean_iou": float(np.mean(ious)) if ious else float("nan"),
            "pose_acc": pose_ok / pose_n if pose_n else float("nan"),
            "n_pred": n_pred, "n_true": n_true}


def single_annotator_final(coco: dict) -> dict[int, list]:
    out: dict[int, list] = {}
    for a in coco["annotations"]:
        out.setdefault(a["image_id"], []).append(
            (np.array(a["bbox"], dtype=float), a["attributes"].get("pose", "unknown"), "annotator"))
    return out


__all__ = ["dawid_skene_binary", "scores", "resolve", "evaluate_final", "single_annotator_final"]
