"""Симуляція кількох анотаторів з різною якістю роботи.

Кожен анотатор — шумний оракул (oracle.make_noisy: пропуски, зсуви, хибні рамки) плюс
неточність малювання рамок (дрібне тремтіння координат, як у живих людей) і помилки атрибута
пози. Профілі «уважний / середній / неуважний» задають різні рівні цих помилок.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from oracle import NoiseConfig, make_noisy


@dataclass
class AnnotatorProfile:
    name: str
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    jitter: float = 0.05        # σ зсуву координат у частках розміру рамки
    p_pose_flip: float = 0.15   # імовірність поставити іншу позу (якщо поза відома)


def default_panel() -> list[AnnotatorProfile]:
    return [
        AnnotatorProfile("careful", NoiseConfig(frac_noisy_images=0.15, p_miss=0.10, p_shift=0.05,
                                                rate_spurious=0.05), jitter=0.03, p_pose_flip=0.05),
        AnnotatorProfile("average", NoiseConfig(), jitter=0.05, p_pose_flip=0.15),
        AnnotatorProfile("sloppy", NoiseConfig(frac_noisy_images=0.5, p_miss=0.30, p_shift=0.20,
                                               rate_spurious=0.20), jitter=0.08, p_pose_flip=0.30),
    ]


def _jitter_box(b: list[float], s: float, W: float, H: float, rng: np.random.Generator) -> list[float]:
    x, y, w, h = b
    w2, h2 = w * np.exp(rng.normal(0, s)), h * np.exp(rng.normal(0, s))
    x2 = float(np.clip(x + rng.normal(0, s) * w + (w - w2) / 2, 0, max(W - w2, 0)))
    y2 = float(np.clip(y + rng.normal(0, s) * h + (h - h2) / 2, 0, max(H - h2, 0)))
    return [x2, y2, float(w2), float(h2)]


def annotate(truth: dict, prof: AnnotatorProfile, seed: int) -> tuple[dict, list[dict]]:
    """Розмітка одного анотатора: (COCO, список внесених грубих помилок)."""
    cfg = NoiseConfig(**{**asdict(prof.noise), "seed": seed})
    noisy, errors = make_noisy(truth, cfg)
    rng = np.random.default_rng(seed + 7919)
    poses = sorted({a["attributes"]["pose"] for a in truth["annotations"]} - {"unknown"})
    size = {im["id"]: (im["width"], im["height"]) for im in truth["images"]}
    anns = []
    for a in noisy["annotations"]:
        a = {**a, "attributes": dict(a["attributes"])}
        if prof.jitter > 0:
            a["bbox"] = _jitter_box(a["bbox"], prof.jitter, *size[a["image_id"]], rng)
        p = a["attributes"].get("pose", "unknown")
        if p != "unknown" and len(poses) > 1 and rng.random() < prof.p_pose_flip:
            a["attributes"]["pose"] = str(rng.choice([q for q in poses if q != p]))
        a["attributes"]["provenance"] = "annotator"
        anns.append(a)
    return {**noisy, "annotations": anns}, errors


def simulate_panel(truth: dict, panel: list[AnnotatorProfile], seed: int) -> dict[str, dict]:
    """{ім'я анотатора: COCO} — кожен розмічає всі зображення незалежно."""
    return {p.name: annotate(truth, p, seed * 100 + k)[0] for k, p in enumerate(panel)}


__all__ = ["AnnotatorProfile", "default_panel", "annotate", "simulate_panel"]
