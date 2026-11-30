"""Валідаційна частина з пулу SARD: ~10% блоків кадрів з буфером, як у harmonize_sard.py.

На val обирається стартова модель і розклад навчання; тест SARD — лише для фінальних чисел.
Знімки лишаються в images/pool, змінюються лише списки:
  data/processed/sard/val.json, pool_al.json (новий пул АМН), split_val.json (статистика)
  python src/split_val.py
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / "data/processed/sard"


def subset(coco: dict, ids: set[int], desc: str) -> dict:
    return {"info": {"description": desc}, "categories": coco["categories"],
            "images": [im for im in coco["images"] if im["id"] in ids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--guard", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    pool = json.loads((SARD / "pool.json").read_text(encoding="utf-8"))
    fids = sorted({im["frame_id"] for im in pool["images"]})
    blocks = sorted({f // a.block for f in fids})
    val_blocks = set(random.Random(a.seed).sample(blocks, round(a.val_frac * len(blocks))))
    val_f = sorted(f for f in fids if f // a.block in val_blocks)

    def near_val(f: int) -> bool:
        i = bisect.bisect_left(val_f, f)
        return any(0 <= j < len(val_f) and abs(val_f[j] - f) <= a.guard for j in (i - 1, i))

    vs = set(val_f)
    split_of = {f: "val" if f in vs else (None if near_val(f) else "pool") for f in fids}
    ids = {s: {im["id"] for im in pool["images"] if split_of[im["frame_id"]] == s} for s in ("val", "pool")}
    val = subset(pool, ids["val"], "SARD val (from pool, frame blocks + guard)")
    new_pool = subset(pool, ids["pool"], "SARD pool for AL (without val and guard)")
    (SARD / "val.json").write_text(json.dumps(val), encoding="utf-8")
    (SARD / "pool_al.json").write_text(json.dumps(new_pool), encoding="utf-8")

    stats = {"seed": a.seed, "block": a.block, "val_frac": a.val_frac, "guard": a.guard,
             "frames_dropped_by_guard": sum(v is None for v in split_of.values())}
    for name, c in (("val", val), ("pool_al", new_pool), ("pool_before", pool)):
        fr = {im["frame_id"] for im in c["images"]}
        stats[name] = {"tiles": len(c["images"]), "people": len(c["annotations"]), "frames": len(fr),
                       "blocks": len({f // a.block for f in fr}),
                       "tiles_with_people": len({x["image_id"] for x in c["annotations"]})}
    (SARD / "split_val.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
