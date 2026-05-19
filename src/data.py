"""Build train/val splits from DriveLM-nuScenes v1.1.

Inputs (download separately, see README):
- DriveLM v1.1 train annotations:  v1_1_train_nus.json  (~185 MB)
- DriveLM image bundle (extracted): drivelm_imgs/nuscenes/samples/CAM_*/...

Outputs:
- data/train.json     (3200 records, stratified by qtype)
- data/val.json       (500 records,  stratified by qtype)
- data/val_small.json (200 records,  stratified by qtype) - used for eval reporting

Defense: ≤10k samples per assignment recommendation; behavior over-weighted
(12.5% of train vs 1.1% raw) so the adapter sees enough behavior examples.
"""
from __future__ import annotations
import argparse, json, os, random
from collections import Counter, defaultdict


def resolve_image_path(rel_path: str, img_root: str) -> str:
    """DriveLM v1.1 paths look like '../nuscenes/samples/CAM_FRONT/....jpg'."""
    return os.path.normpath(os.path.join(img_root, rel_path.lstrip("./")))


def build_records(v11_path: str, img_root: str) -> list[dict]:
    with open(v11_path) as f:
        v11 = json.load(f)

    records, missing = [], 0
    for scene_token, scene in v11.items():
        scene_desc = scene.get("scene_description", "")
        for frame_token, frame in scene["key_frames"].items():
            cams = {cam: resolve_image_path(p, img_root)
                    for cam, p in frame["image_paths"].items()}
            front = cams.get("CAM_FRONT")
            if not (front and os.path.exists(front)):
                missing += 1
                continue
            for qtype, qa_list in frame.get("QA", {}).items():
                for qa in qa_list:
                    q, a = qa.get("Q", "").strip(), qa.get("A", "").strip()
                    if not q or not a:
                        continue
                    records.append({
                        "image": front,
                        "cams":  cams,
                        "question":    q,
                        "answer":      a,
                        "qtype":       qtype,
                        "frame_token": frame_token,
                        "scene_token": scene_token,
                        "scene_desc":  scene_desc,
                    })
    print(f"records: {len(records)}, frames missing CAM_FRONT: {missing}")
    print(f"by qtype: {dict(Counter(r['qtype'] for r in records))}")
    return records


def stratified_split(records, train_per_qtype, val_per_qtype, seed=42):
    rng = random.Random(seed)
    by_qtype = defaultdict(list)
    for r in records:
        by_qtype[r["qtype"]].append(r)

    train, val = [], []
    for qtype, rs in by_qtype.items():
        rng.shuffle(rs)
        n_val   = val_per_qtype.get(qtype, 50)
        n_train = train_per_qtype.get(qtype, 500)
        val.extend(rs[:n_val])
        train.extend(rs[n_val:n_val + n_train])
    rng.shuffle(train); rng.shuffle(val)
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v11", default="v1_1_train_nus.json",
                    help="Path to DriveLM v1.1 train JSON")
    ap.add_argument("--img-root", default="drivelm_imgs",
                    help="Folder containing nuscenes/samples/CAM_*/")
    ap.add_argument("--out", default="data", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    records = build_records(args.v11, args.img_root)

    TRAIN = {"perception": 1200, "prediction": 900, "planning": 700, "behavior": 400}
    VAL   = {"perception": 200,  "prediction": 150, "planning": 100, "behavior": 50}
    train, val = stratified_split(records, TRAIN, VAL)
    print(f"train: {len(train)}, val: {len(val)}")
    print(f"val by qtype: {dict(Counter(r['qtype'] for r in val))}")

    # Smaller eval set (used for results reporting)
    VAL_SMALL = {"perception": 80, "prediction": 60, "planning": 40, "behavior": 20}
    by_qtype = defaultdict(list)
    for r in val:
        by_qtype[r["qtype"]].append(r)
    val_small = []
    for qtype, rs in by_qtype.items():
        val_small.extend(rs[:VAL_SMALL.get(qtype, 30)])
    random.Random(42).shuffle(val_small)

    with open(os.path.join(args.out, "train.json"),     "w") as f: json.dump(train,     f)
    with open(os.path.join(args.out, "val.json"),       "w") as f: json.dump(val,       f)
    with open(os.path.join(args.out, "val_small.json"), "w") as f: json.dump(val_small, f)
    print(f"saved {args.out}/{{train,val,val_small}}.json")


if __name__ == "__main__":
    main()
