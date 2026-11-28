"""Узгодженість анотаторів (inter-annotator agreement) для рамок і атрибутів.

Рамки різних анотаторів на одному зображенні групуються в кластери за IoU: кластер — «один
об'єкт», який бачили деякі анотатори. Далі:
  - попарна F1 і середній IoU зіставлених рамок;
  - Krippendorff's α (номінальна) для наявності рамки в кластері і для пози;
  - Fleiss' κ і попарна Cohen's κ для пози (кластери, де рамку поставили всі).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from oracle import iou_xywh

MATCH_IOU = 0.5


@dataclass
class Cluster:
    image_id: int
    members: dict[int, int] = field(default_factory=dict)   # анотатор -> індекс рамки
    boxes: dict[int, np.ndarray] = field(default_factory=dict)
    poses: dict[int, str] = field(default_factory=dict)

    def mean_box(self, weights: dict[int, float] | None = None) -> np.ndarray:
        js = list(self.boxes)
        w = np.array([1.0 if weights is None else weights[j] for j in js])
        return (np.stack([self.boxes[j] for j in js]) * w[:, None]).sum(0) / max(w.sum(), 1e-9)


def boxes_by_image(coco: dict) -> dict[int, tuple[np.ndarray, list[str]]]:
    out: dict[int, tuple[list, list]] = {im["id"]: ([], []) for im in coco["images"]}
    for a in coco["annotations"]:
        out[a["image_id"]][0].append(a["bbox"])
        out[a["image_id"]][1].append(a.get("attributes", {}).get("pose", "unknown"))
    return {k: (np.array(b, dtype=float).reshape(-1, 4), p) for k, (b, p) in out.items()}


def greedy_match(a: np.ndarray, b: np.ndarray, thr: float = MATCH_IOU) -> list[tuple[int, int, float]]:
    """Жадібне зіставлення рамок a і b за спаданням IoU -> [(i, j, iou)]."""
    iou = iou_xywh(a, b)
    out = []
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        out.append((int(i), int(j), float(iou[i, j])))
        iou[i, :] = -1
        iou[:, j] = -1
    return out


def cluster_image(image_id: int, per_annotator: list[tuple[np.ndarray, list[str]]],
                  thr: float = MATCH_IOU) -> list[Cluster]:
    """Рамки анотаторів 0..n-1 одного зображення -> кластери (≤1 рамка від анотатора в кластері)."""
    clusters: list[Cluster] = []
    for j, (boxes, poses) in enumerate(per_annotator):
        if len(clusters) and len(boxes):
            reps = np.stack([c.mean_box() for c in clusters])
            iou = iou_xywh(boxes, reps)
            iou[:, [k for k, c in enumerate(clusters) if j in c.members]] = -1
            used = set()
            while iou.size and iou.max() >= thr:
                b, k = np.unravel_index(iou.argmax(), iou.shape)
                c = clusters[k]
                c.members[j], c.boxes[j], c.poses[j] = int(b), boxes[b], poses[b]
                used.add(int(b))
                iou[b, :] = -1
                iou[:, k] = -1
        else:
            used = set()
        for b in range(len(boxes)):
            if b not in used:
                clusters.append(Cluster(image_id, {j: b}, {j: boxes[b]}, {j: poses[b]}))
    return clusters


def cluster_all(annotations: list[dict], thr: float = MATCH_IOU) -> list[Cluster]:
    """annotations — COCO кожного анотатора (однаковий набір зображень)."""
    per = [boxes_by_image(c) for c in annotations]
    ids = sorted(per[0])
    out = []
    for i in ids:
        out.extend(cluster_image(i, [p.get(i, (np.zeros((0, 4)), [])) for p in per], thr))
    return out


# ---------------- статистики узгодженості ----------------

def krippendorff_alpha_nominal(units: list[list]) -> float:
    """α Кріппендорфа для номінальних даних. units — значення кожної одиниці від усіх
    кодувальників; None — пропуск. Одиниці з <2 значеннями не враховуються."""
    vals = sorted({v for u in units for v in u if v is not None}, key=str)
    if len(vals) < 2:
        return 1.0
    idx = {v: k for k, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in units:
        u = [v for v in u if v is not None]
        if len(u) < 2:
            continue
        cnt = np.zeros(len(vals))
        for v in u:
            cnt[idx[v]] += 1
        o += (np.outer(cnt, cnt) - np.diag(cnt)) / (len(u) - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    d_o = o.sum() - np.trace(o)
    d_e = (n_c.sum() ** 2 - (n_c ** 2).sum()) / (n - 1)
    return 1.0 - d_o / d_e if d_e > 0 else 1.0


def fleiss_kappa(counts: np.ndarray) -> float:
    """κ Фляйса; counts[i, k] — скільки оцінювачів віднесли об'єкт i до категорії k
    (однакова кількість оцінювачів на кожен об'єкт)."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(1)
    if len(counts) == 0 or not np.allclose(n, n[0]) or n[0] < 2:
        return float("nan")
    n = n[0]
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.sum(0) / counts.sum()
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe)) if pe < 1 else 1.0


def cohen_kappa(a: list, b: list) -> float:
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b), key=str)
    if len(cats) < 2:
        return 1.0
    po = float(np.mean([x == y for x, y in zip(a, b)]))
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def pairwise_box_agreement(a: dict, b: dict, thr: float = MATCH_IOU) -> dict:
    """F1 між двома анотаторами (один як «еталон» іншого — F1 симетрична) і середній IoU."""
    pa, pb = boxes_by_image(a), boxes_by_image(b)
    tp = na = nb = 0
    ious = []
    for i in pa:
        ba, bb = pa[i][0], pb.get(i, (np.zeros((0, 4)), []))[0]
        m = greedy_match(ba, bb, thr)
        tp += len(m)
        na += len(ba)
        nb += len(bb)
        ious += [x[2] for x in m]
    return {"f1": 2 * tp / (na + nb) if na + nb else 1.0, "n_matched": tp,
            "mean_iou": float(np.mean(ious)) if ious else float("nan")}


def agreement_report(names: list[str], annotations: list[dict], clusters: list[Cluster]) -> dict:
    n = len(names)
    pairs = {}
    for x, y in combinations(range(n), 2):
        pairs[f"{names[x]}~{names[y]}"] = pairwise_box_agreement(annotations[x], annotations[y])
    presence = [[1 if j in c.members else 0 for j in range(n)] for c in clusters]
    rep = {
        "n_annotators": n, "n_clusters": len(clusters),
        "share_clusters_unanimous": float(np.mean([len(c.members) == n for c in clusters])),
        "pairwise": pairs,
        "mean_pairwise_f1": float(np.mean([p["f1"] for p in pairs.values()])),
        "mean_pairwise_iou": float(np.nanmean([p["mean_iou"] for p in pairs.values()])),
        "alpha_box_presence": krippendorff_alpha_nominal(presence),
    }
    pose_units = [[c.poses.get(j) for j in range(n)] for c in clusters]
    pose_units = [[None if v in (None, "unknown") else v for v in u] for u in pose_units]
    if any(sum(v is not None for v in u) >= 2 for u in pose_units):
        rep["alpha_pose"] = krippendorff_alpha_nominal(pose_units)
        full = [u for u in pose_units if all(v is not None for v in u)]
        cats = sorted({v for u in full for v in u})
        counts = np.array([[u.count(c) for c in cats] for u in full])
        rep["fleiss_kappa_pose"] = fleiss_kappa(counts) if len(full) else float("nan")
        rep["n_pose_units_full"] = len(full)
        rep["cohen_kappa_pose"] = {}
        for x, y in combinations(range(n), 2):
            both = [(u[x], u[y]) for u in pose_units if u[x] is not None and u[y] is not None]
            rep["cohen_kappa_pose"][f"{names[x]}~{names[y]}"] = cohen_kappa(
                [p for p, _ in both], [q for _, q in both])
    return rep


def image_disagreement(clusters: list[Cluster], n: int) -> dict[int, float]:
    """Частка неодностайних кластерів на зображенні (0 — повна згода). Сигнал для АН/експерта."""
    by: dict[int, list[bool]] = {}
    for c in clusters:
        by.setdefault(c.image_id, []).append(len(c.members) < n)
    return {i: float(np.mean(v)) for i, v in by.items()}


__all__ = ["Cluster", "boxes_by_image", "greedy_match", "cluster_image", "cluster_all",
           "krippendorff_alpha_nominal", "fleiss_kappa", "cohen_kappa",
           "pairwise_box_agreement", "agreement_report", "image_disagreement"]
