import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    gaussian_filter,
    label,
)

from gmm_em_core import NumericalGMM1D, verify_against_sklearn
from metrics import _extract_patient_ids, evaluate_patient_level

DATA_DIR = Path("veri_hazir")
sys.path.insert(0, str(DATA_DIR))
from veri_yukle import yukle


def preprocess_slice(img: np.ndarray):
    fg = img > 0.0
    if np.sum(fg) < 50:
        return img, fg, fg

    # Beyin dış çeperindeki parlak artefaktları bastırmak için iç maske (eroded ROI)
    filled = binary_fill_holes(fg)
    inner_roi = binary_erosion(filled, iterations=3) & fg
    if np.sum(inner_roi) < 50:
        inner_roi = fg

    # Hafif Gaussian yumuşatma ile tek piksellik tuz-biber gürültüsünü azalt
    smooth = gaussian_filter(img, sigma=0.8)

    # Beyin içi Z-score normalizasyonu
    vals = smooth[fg]
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals)) + 1e-6
    norm_img = np.zeros_like(img, dtype=np.float32)
    norm_img[fg] = (smooth[fg] - mean_v) / std_v

    return norm_img, fg, inner_roi


def postprocess_mask(mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none" or not np.any(mask):
        return mask.astype(np.uint8)

    struct = np.ones((3, 3), dtype=bool)
    m = binary_opening(mask > 0, structure=struct)
    m = binary_closing(m, structure=struct)
    m = binary_fill_holes(m)

    if mode == "open_close":
        return m.astype(np.uint8)

    # Bağlı bileşen analizi: küçük yanlış pozitif adacıkları temizle
    labeled, num_features = label(m)
    if num_features == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0

    if mode == "cc_clean":
        keep = sizes >= 25
        keep[0] = False
        return keep[labeled].astype(np.uint8)

    if mode == "top2_cc":
        valid_labels = [lbl for lbl in range(1, len(sizes)) if sizes[lbl] >= 20]
        if not valid_labels:
            return np.zeros_like(mask, dtype=np.uint8)
        top_labels = sorted(valid_labels, key=lambda l: sizes[l], reverse=True)[:2]
        out = np.isin(labeled, top_labels)
        return out.astype(np.uint8)

    return m.astype(np.uint8)


def main():
    t0 = time.time()
    print("[1/4] Doğrulama verisi (val) yükleniyor...", flush=True)
    X_val, y_val, ids_val = yukle("val")
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.uint8)

    patient_ids = _extract_patient_ids(ids_val)
    n_patients = len(set(patient_ids))
    N, H, W = X_val.shape
    print(f"[2/4] Yüklendi: {X_val.shape}, hasta sayısı: {n_patients}", flush=True)

    X_norm = np.zeros_like(X_val, dtype=np.float32)
    fg_masks_all = np.zeros((N, H, W), dtype=bool)
    inner_rois_all = np.zeros((N, H, W), dtype=bool)

    for i in range(N):
        X_norm[i], fg_masks_all[i], inner_rois_all[i] = preprocess_slice(X_val[i])

    pos_indices = np.where(np.sum(y_val, axis=(1, 2)) > 0)[0]
    sample_idx = int(pos_indices[0]) if len(pos_indices) > 0 else 0
    fg_sample = X_norm[sample_idx][fg_masks_all[sample_idx]]
    sk_check = verify_against_sklearn(fg_sample, n_components=3)
    with open("sklearn_verification.json", "w", encoding="utf-8") as f:
        json.dump(sk_check, f, indent=2)
    print(f"[3/4] sklearn kontrolü bitti: {sk_check}", flush=True)

    unique_patients = sorted(list(set(patient_ids)))
    patient_slice_indices = {
        pid: [i for i, p in enumerate(patient_ids) if p == pid]
        for pid in unique_patients
    }

    candidate_K = [4, 5, 6]
    candidate_reg = [1e-4, 1e-3]
    candidate_thresholds = [0.7, 0.85, 0.92, 0.96]
    candidate_morph = ["open_close", "cc_clean", "top2_cc"]

    best_score = -1.0
    best_cfg = None
    best_probs = None
    best_preds = None
    logs = []

    for K in candidate_K:
        for reg in candidate_reg:
            step_t0 = time.time()
            posteriors_cache = [None] * N
            n_fail_patients = 0

            for pid in unique_patients:
                idxs = patient_slice_indices[pid]
                patient_pixels = [X_norm[i][fg_masks_all[i]] for i in idxs if np.any(fg_masks_all[i])]
                if not patient_pixels:
                    continue
                all_pix = np.concatenate(patient_pixels)
                if all_pix.size < K * 20:
                    continue

                if all_pix.size > 60000:
                    rng = np.random.default_rng(42)
                    fit_pix = rng.choice(all_pix, size=60000, replace=False)
                else:
                    fit_pix = all_pix

                gmm = NumericalGMM1D(
                    n_components=K,
                    reg_covar=reg,
                    tol=1e-3,
                    max_iter=80,
                    n_init=3,
                    random_state=42,
                )
                gmm.fit(fit_pix)
                if not gmm.converged_:
                    n_fail_patients += 1
                    continue

                for i in idxs:
                    fg = fg_masks_all[i]
                    if np.any(fg):
                        posteriors_cache[i] = gmm.predict_proba(X_norm[i][fg]).astype(np.float32)

            print(
                f"  -> K={K}, reg={reg} bitti ({time.time() - step_t0:.1f}s), yakınsamayan hasta: {n_fail_patients}",
                flush=True,
            )

            for top_k in [1]:
                p_topk = np.zeros((N, H, W), dtype=np.float32)
                for i in range(N):
                    post = posteriors_cache[i]
                    if post is not None:
                        slice_prob = np.zeros((H, W), dtype=np.float32)
                        slice_prob[fg_masks_all[i]] = np.sum(post[:, -top_k:], axis=1)
                        slice_prob[~inner_rois_all[i]] = 0.0
                        p_topk[i] = slice_prob

                for thresh in candidate_thresholds:
                    for morph in candidate_morph:
                        preds = np.zeros((N, H, W), dtype=np.uint8)
                        for i in range(N):
                            raw_bin = (p_topk[i] >= thresh).astype(np.uint8)
                            preds[i] = postprocess_mask(raw_bin, morph)

                        m = evaluate_patient_level(X_val, y_val, ids_val, preds)
                        row = {
                            "n_components": K,
                            "reg_covar": reg,
                            "top_k_components": top_k,
                            "prob_threshold": thresh,
                            "morph_mode": morph,
                            "failed_patients": n_fail_patients,
                            **m,
                        }
                        logs.append(row)

                        if m["primary_mean_patient_dice"] > best_score:
                            best_score = m["primary_mean_patient_dice"]
                            best_cfg = row.copy()
                            best_probs = p_topk.copy()
                            best_preds = preds.copy()

    pd.DataFrame(logs).to_csv("ip2_val_grid_results.csv", index=False)
    with open("best_ip2_config.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2)

    np.save("tahmin_val_gmm.npy", best_preds.astype(np.uint8))
    np.save("olasilik_val_gmm.npy", best_probs.astype(np.float32))

    print(f"\n[4/4] TAMAMLANDI ({time.time() - t0:.1f}s)", flush=True)
    print(json.dumps(best_cfg, indent=2), flush=True)


if __name__ == "__main__":
    main()
