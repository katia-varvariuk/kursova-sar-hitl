"""Еталонна підвибірка SARD з позою і видимістю (шар 1), розмічена людиною в Label Studio.

  python src/sard_attributes.py create
  python src/sard_attributes.py push --project <id> --n 80
  python src/sard_attributes.py pull --project <id>
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from labelstudio_io import DOC_ROOT_IN_CONTAINER, LS, LOG_DIR, ROOT, rel_url

SARD = ROOT / "data/processed/sard"
SPLITS = ("pool", "test")
POSE_UA = {"стоїть": "standing", "йде": "walking", "сидить": "sitting", "нахилена": "bent",
           "на колінах": "kneeling", "лежить": "lying", "невизначено": "unknown"}
VIS_UA = {"повна": "full", "часткова": "partial", "частково засипана": "partially_buried",
          "невизначено": "unknown"}


def load(split: str) -> dict:
    return json.loads((SARD / f"{split}.json").read_text(encoding="utf-8"))


def cmd_create(a) -> None:
    ls = LS()
    proj = ls.req("POST", "/api/projects", json={
        "title": a.title, "label_config": (ROOT / "labelstudio/pose_visibility.xml").read_text(encoding="utf-8"),
        "description": "Шар 1 SARD: поза і видимість для готових рамок (еталонна підвибірка)",
        "show_collab_predictions": True})
    ls.req("POST", "/api/storages/localfiles", json={
        "project": proj["id"], "title": "kursova data",
        "path": f"{DOC_ROOT_IN_CONTAINER}/data", "use_blob_urls": False})
    print(f"project id={proj['id']}  {ls.url}/projects/{proj['id']}")


def sample(n: int, seed: int) -> list[tuple[str, dict, list[dict]]]:
    # рівномірно за блоками кадрів, лише тайли з людьми
    by_block: dict[str, list] = {}
    for split in SPLITS:
        coco = load(split)
        anns: dict[int, list] = {}
        for x in coco["annotations"]:
            anns.setdefault(x["image_id"], []).append(x)
        for im in coco["images"]:
            if im["id"] in anns:
                by_block.setdefault(im["scene"], []).append((split, im, anns[im["id"]]))
    rng = random.Random(seed)
    for v in by_block.values():
        rng.shuffle(v)
    blocks = sorted(by_block)
    rng.shuffle(blocks)
    out, k = [], 0
    while len(out) < n and any(by_block.values()):
        b = blocks[k % len(blocks)]
        if by_block[b]:
            out.append(by_block[b].pop())
        k += 1
    return out


def cmd_push(a) -> None:
    ls = LS()
    tasks = []
    for split, im, anns in sample(a.n, a.seed):
        W, H = im["width"], im["height"]
        result = [{"id": f"a{x['id']}", "from_name": "person_box", "to_name": "image",
                   "type": "rectanglelabels", "original_width": W, "original_height": H,
                   "value": {"x": 100 * x["bbox"][0] / W, "y": 100 * x["bbox"][1] / H,
                             "width": 100 * x["bbox"][2] / W, "height": 100 * x["bbox"][3] / H,
                             "rotation": 0, "rectanglelabels": ["person"]}} for x in anns]
        tasks.append({"data": {"image": rel_url(SARD / "images" / im["file_name"]), "split": split,
                               "image_id": im["id"], "scene": im["scene"],
                               "hint": f"Людей: {len(anns)}. Клікніть кожну рамку → поза (q–u) і видимість (a–f) → Submit."},
                      "predictions": [{"model_version": "original_dataset", "result": result}]})
    ls.req("POST", f"/api/projects/{a.project}/import", json=tasks)
    print(f"{len(tasks)} задач, {sum(len(t['predictions'][0]['result']) for t in tasks)} рамок -> проєкт {a.project}")


def cmd_pull(a) -> None:
    ls = LS()
    data = ls.req("GET", f"/api/projects/{a.project}/export?exportType=JSON&download_all_tasks=false")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"project{a.project}_pose_visibility_export.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8")
    labels: dict[tuple[str, int], dict] = {}   # (split, ann_id) -> {pose, visibility}
    rows = []
    for t in data:
        if not t.get("annotations"):
            continue
        ann = t["annotations"][-1]
        for r in ann["result"]:
            if r.get("from_name") not in ("pose", "visibility") or not str(r.get("id", "")).startswith("a"):
                continue
            v = r["value"]["choices"][0]
            v = (POSE_UA if r["from_name"] == "pose" else VIS_UA).get(v, v)
            labels.setdefault((t["data"]["split"], int(r["id"][1:])), {})[r["from_name"]] = v
        rows.append({"task": t["id"], "image_id": t["data"]["image_id"], "split": t["data"]["split"],
                     "lead_time_s": ann.get("lead_time"), "annotator": ann.get("completed_by")})
    n_set = Counter()
    for split in SPLITS:
        coco = load(split)
        for x in coco["annotations"]:
            if (split, x["id"]) in labels:  # id анотацій повторюються між pool і test
                at = x.setdefault("attributes", {})
                for k, v in labels[(split, x["id"])].items():
                    at[k] = v
                    at[f"{k}_provenance"] = "annotator"
                    n_set[k] += 1
        (SARD / f"{split}.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    tab = ROOT / "reports/tables"
    df = pd.DataFrame([{"split": k[0], "ann_id": k[1], **v} for k, v in labels.items()])
    dist = pd.concat([df["pose"].value_counts().rename_axis("value").reset_index().assign(attribute="pose")
                      if "pose" in df else pd.DataFrame(),
                      df["visibility"].value_counts().rename_axis("value").reset_index().assign(attribute="visibility")
                      if "visibility" in df else pd.DataFrame()])
    dist.to_csv(tab / "sard_pose_visibility.csv", index=False)
    pd.DataFrame(rows).to_csv(LOG_DIR / f"project{a.project}_pose_visibility_tasks.csv", index=False)
    print(f"задач {len(rows)}, рамок з позою {n_set['pose']}, з видимістю {n_set['visibility']}")
    print(dist.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("--title", default="SARD: поза і видимість (еталон)")
    p = sub.add_parser("push"); p.add_argument("--project", type=int, required=True)
    p.add_argument("--n", type=int, default=80); p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("pull"); q.add_argument("--project", type=int, required=True)
    a = ap.parse_args()
    {"create": cmd_create, "push": cmd_push, "pull": cmd_pull}[a.cmd](a)


if __name__ == "__main__":
    main()
