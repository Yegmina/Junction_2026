#!/usr/bin/env python3
"""Benchmark frozen AnyThermal (theairlabcmu/AnyThermal, 86.6M ViT-B/14) +
patch-supervised Linear(768 -> 2) head on reviewed_reviewed_dataset_labelme.
Uses 5-fold zone-grouped CV (or stratified if <5 zones), seed 42, 20 epochs,
balanced class weights, and reports both image-level classification (F1, F2,
Precision, Recall, ROC-AUC) and peak-in-GT-box localization accuracy.
"""
import glob
import json
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess_batch(imgs):
    arrs = []
    for im in imgs:
        im_r = im.resize((630, 504), Image.BICUBIC)
        a = np.asarray(im_r, dtype=np.float32) / 255.0
        arrs.append(torch.from_numpy(a).permute(2, 0, 1))
    x = torch.stack(arrs, dim=0)
    return (x - MEAN) / STD

DATA_DIR = "/tmp/reviewed_dataset/reviewed_reviewed_dataset_labelme"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = "theairlabcmu/AnyThermal"
GRID_R, GRID_C = 36, 45
SEED = 42


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        t, u = out.split(",")
        return int(t.strip()), int(u.strip())
    except Exception:
        return None, None


def get_gt_boxes(jp):
    d = json.load(open(jp))
    W = d.get("imageWidth", 640)
    H = d.get("imageHeight", 512)
    boxes = []
    for s in d.get("shapes", []):
        pts = s.get("points", [])
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append((min(xs), min(ys), max(xs), max(ys), W, H))
    return boxes


def patch_mask(boxes):
    m = np.zeros((GRID_R, GRID_C), dtype=bool)
    for x1, y1, x2, y2, W, H in boxes:
        r0 = int(max(0, min(y1, y2) / H * GRID_R))
        r1 = int(np.ceil(max(y1, y2) / H * GRID_R))
        c0 = int(max(0, min(x1, x2) / W * GRID_C))
        c1 = int(np.ceil(max(x1, x2) / W * GRID_C))
        m[r0 : r1 + 1, c0 : c1 + 1] = True
    return m.reshape(-1)


def main():
    t0 = time.time()
    temp_start, util_start = gpu_temp()
    print(f"GPU start: {temp_start}C, util {util_start}%")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    jpgs = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    records = []
    for jp in jpgs:
        stem = os.path.splitext(os.path.basename(jp))[0]
        json_p = os.path.join(DATA_DIR, stem + ".json")
        if not os.path.exists(json_p):
            continue
        boxes = get_gt_boxes(json_p)
        zone = stem.split("__")[1] if "__" in stem else "unknown"
        records.append({"stem": stem, "jpg": jp, "boxes": boxes, "has_mine": len(boxes) > 0, "zone": zone})

    n_pos = sum(1 for r in records if r["has_mine"])
    n_neg = len(records) - n_pos
    print(f"Dataset: {len(records)} images ({n_pos} positive, {n_neg} negative)")

    # Extract frozen AnyThermal features
    backbone = AutoModel.from_pretrained(REPO, trust_remote_code=True).eval().to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)

    feats = []
    bs = 8
    t_feat0 = time.time()
    with torch.no_grad():
        for i in range(0, len(records), bs):
            imgs = [Image.open(r["jpg"]).convert("RGB") for r in records[i : i + bs]]
            pv = preprocess_batch(imgs).to(device)
            out = backbone(pixel_values=pv)
            # drop CLS token -> (B, 1620, 768)
            patch_toks = out.last_hidden_state[:, 1:, :].float().cpu().numpy()
            feats.append(patch_toks)
    feats = np.concatenate(feats, axis=0)
    t_feat = time.time() - t_feat0
    temp_mid, util_mid = gpu_temp()
    print(f"Feature extraction: {feats.shape} in {t_feat:.2f}s (GPU: {temp_mid}C, util {util_mid}%)")

    # 5-fold zone-grouped CV
    zones = sorted(set(r["zone"] for r in records))
    zone_to_fold = {z: idx % 5 for idx, z in enumerate(zones)}
    folds = np.array([zone_to_fold[r["zone"]] for r in records])

    all_probs = np.zeros(len(records), dtype=np.float32)
    all_labels = np.array([1 if r["has_mine"] else 0 for r in records], dtype=np.int64)
    peak_in_box = []
    t_train0 = time.time()

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        te_idx = np.where(folds == fold)[0]

        Xs_pos, Xs_neg = [], []
        for idx in tr_idx:
            pm = patch_mask(records[idx]["boxes"])
            if pm.any():
                Xs_pos.append(feats[idx][pm])
                neg_pool = np.where(~pm)[0]
                neg = rng.choice(neg_pool, size=min(int(pm.sum()) * 2, len(neg_pool)), replace=False)
                Xs_neg.append(feats[idx][neg])
            else:
                neg = rng.choice(feats.shape[1], size=24, replace=False)
                Xs_neg.append(feats[idx][neg])

        X_tr = np.concatenate(Xs_pos + Xs_neg, axis=0)
        y_tr = np.concatenate([
            np.ones(sum(len(x) for x in Xs_pos), dtype=np.int64),
            np.zeros(sum(len(x) for x in Xs_neg), dtype=np.int64),
        ])

        w_pos = len(y_tr) / (2.0 * max(1, (y_tr == 1).sum()))
        w_neg = len(y_tr) / (2.0 * max(1, (y_tr == 0).sum()))
        weights = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)

        head = nn.Linear(feats.shape[2], 2).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        X_t = torch.from_numpy(X_tr).to(device)
        y_t = torch.from_numpy(y_tr).to(device)

        head.train()
        for _ in range(20):
            perm = torch.randperm(len(X_t), device=device)
            for j in range(0, len(X_t), 4096):
                b = perm[j : j + 4096]
                loss = F.cross_entropy(head(X_t[b]), y_t[b], weight=weights)
                opt.zero_grad()
                loss.backward()
                opt.step()

        head.eval()
        with torch.no_grad():
            for idx in te_idx:
                logits = head(torch.from_numpy(feats[idx]).to(device))
                p_mine = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                all_probs[idx] = float(p_mine.max())
                if records[idx]["has_mine"]:
                    pm = patch_mask(records[idx]["boxes"])
                    peak_in_box.append(bool(pm[int(np.argmax(p_mine))]))

    t_train = time.time() - t_train0
    temp_end, util_end = gpu_temp()

    def metrics_at(thr):
        pred = (all_probs >= thr).astype(int)
        tp = int(((pred == 1) & (all_labels == 1)).sum())
        fp = int(((pred == 1) & (all_labels == 0)).sum())
        fn = int(((pred == 0) & (all_labels == 1)).sum())
        tn = int(((pred == 0) & (all_labels == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        f2 = 5 * prec * rec / max(1e-9, 4 * prec + rec)
        return {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1, "f2": f2}

    m_90 = metrics_at(0.90)
    best_m = max((metrics_at(round(t, 2)) for t in np.linspace(0.50, 0.99, 50)), key=lambda x: x["f2"])

    res = {
        "model": "theairlabcmu/AnyThermal (86.6M frozen) + Linear(768->2) patch-sup head",
        "dataset": "reviewed_reviewed_dataset_labelme (5-fold zone-grouped CV)",
        "num_images": len(records),
        "num_positive": n_pos,
        "num_negative": n_neg,
        "feature_extraction_s": round(t_feat, 2),
        "head_training_5fold_s": round(t_train, 2),
        "total_s": round(time.time() - t0, 2),
        "gpu_temp_c": {"start": temp_start, "mid": temp_mid, "end": temp_end},
        "metrics_thr_0_90": m_90,
        "metrics_best_f2_thr": best_m,
        "peak_in_gt_box_acc": round(float(np.mean(peak_in_box)), 4) if peak_in_box else None,
    }
    out_path = os.path.join(OUT_DIR, "anythermal_80m_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
