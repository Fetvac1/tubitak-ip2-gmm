"""
gmm_v2.py  -  Çok özellikli GMM ile tümör segmentasyonu + teşhis aracı.

Kullanım:
    python gmm_v2.py diagnose      # mevcut tahmin dosyasını teşhis et
    python gmm_v2.py run val       # grid ara (val üzerinde)
    python gmm_v2.py test          # best_v2_config.json ile test'te SABİT ayarla değerlendir
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_closing, binary_dilation, binary_erosion, binary_fill_holes, binary_opening,
    distance_transform_edt, gaussian_filter, label, uniform_filter,
)
from sklearn.mixture import GaussianMixture

from metrics import _extract_patient_ids, evaluate_patient_level

DATA_DIR = Path("veri_hazir")
sys.path.insert(0, str(DATA_DIR))
from veri_yukle import yukle  # noqa: E402


# ----------------------------------------------------------------------
# 1) TEŞHİS
# ----------------------------------------------------------------------
def diagnose(X, y, preds, out_png="diagnoz.png", n_show=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = y > 0
    pr = preds > 0
    tp = (gt & pr).sum()
    print(f"Piksel bazlı precision   : {tp / max(pr.sum(), 1):.3f}")
    print(f"Piksel bazlı sensitivity : {tp / max(gt.sum(), 1):.3f}")
    print(f"Tahmin/GT alan oranı     : {pr.sum() / max(gt.sum(), 1):.1f}x")
    print(f"Tümör / görüntü oranı    : {gt.mean() * 100:.2f}%")

    pos = np.where(gt.sum(axis=(1, 2)) > 0)[0]
    pick = pos[np.linspace(0, len(pos) - 1, min(n_show, len(pos))).astype(int)]
    fig, ax = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(pick):
        ax[r, 0].imshow(X[i], cmap="gray"); ax[r, 0].set_title(f"görüntü #{i}")
        ax[r, 1].imshow(X[i], cmap="gray"); ax[r, 1].contour(gt[i], colors="lime", linewidths=1)
        ax[r, 1].set_title("GT (yeşil)")
        ax[r, 2].imshow(X[i], cmap="gray"); ax[r, 2].contour(pr[i], colors="red", linewidths=1)
        ax[r, 2].set_title("Tahmin (kırmızı)")
        for a in ax[r]:
            a.axis("off")
    plt.tight_layout(); plt.savefig(out_png, dpi=110)
    print(f"Kaydedildi: {out_png}")


# ----------------------------------------------------------------------
# 2) ÖN İŞLEME VE ÖZELLİKLER
# ----------------------------------------------------------------------
def brain_masks(img, edge_frac=0.14):
    """Baş maskesi + kafatası/kafa derisi halkasını atan iç beyin maskesi.
    edge_frac: kafa yarıçapının bu oranı kadar kenar bandı atılır."""
    fg = img > 0.0
    if fg.sum() < 50:
        return fg, fg
    sm = gaussian_filter(img, 1.0)
    thr = 0.08 * np.percentile(sm[fg], 99)
    head = binary_fill_holes(binary_opening(sm > thr, iterations=2))
    lab, n = label(head)
    if n > 1:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        head = lab == sizes.argmax()
    if head.sum() < 50:
        return fg, fg
    R = np.sqrt(head.sum() / np.pi)
    dist = distance_transform_edt(head)
    inner = head & (dist > edge_frac * R)
    if inner.sum() < 50:
        inner = head
    return head, inner


def slice_features(img, fg, inner):
    """Her piksel için [z, yerel ort, yerel std, sol-sağ asimetri] özellikleri."""
    H, W = img.shape
    sm = gaussian_filter(img, 1.0)
    z = np.zeros((H, W), np.float32)
    v = sm[inner]
    z[fg] = (sm[fg] - v.mean()) / (v.std() + 1e-6)

    loc_mean = uniform_filter(z, 7)
    loc_std = np.sqrt(np.maximum(uniform_filter(z * z, 7) - loc_mean ** 2, 0))

    _, xs = np.nonzero(fg)
    cx = xs.mean()
    shift = int(round(W - 1 - 2 * cx))
    mirrored = np.roll(z[:, ::-1], -shift, axis=1)
    asym = gaussian_filter(np.maximum(z - mirrored, 0), 1.5)

    feats = np.stack([z, loc_mean, loc_std, asym], axis=-1)
    return feats


# ----------------------------------------------------------------------
# 3) SON İŞLEM
# ----------------------------------------------------------------------
def postprocess(mask, keep=2, min_size=30):
    if not mask.any():
        return mask.astype(np.uint8)
    s = np.ones((3, 3), bool)
    m = binary_closing(binary_opening(mask > 0, structure=s), structure=s)
    m = binary_fill_holes(m)
    lab, n = label(m)
    if n == 0:
        return np.zeros_like(mask, np.uint8)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    ids = [i for i in np.argsort(sizes)[::-1][:keep] if sizes[i] >= min_size]
    return np.isin(lab, ids).astype(np.uint8)


def threshold_with_area_cap(prob, inner, thr, max_frac):
    """Eşik uygula; maske beyin alanının max_frac'inden büyükse eşiği yükselt."""
    area = inner.sum()
    m = (prob >= thr) & inner
    if area > 0 and m.sum() > max_frac * area:
        vals = prob[inner]
        t = np.quantile(vals, 1.0 - max_frac)
        m = (prob >= max(thr, t)) & inner
    return m


# ----------------------------------------------------------------------
# 4) ANA AKIŞ
# ----------------------------------------------------------------------
def fit_patient_gmms(feats, fgs, inners, patient_idx, K, reg, seed=42):
    """Her hasta için GMM fit et; olasılıkları (n_pix, K) ve bileşen sırasını döndür."""
    post = [None] * len(feats)
    order = {}
    for pid, idxs in patient_idx.items():
        pix = [feats[i][inners[i]] for i in idxs if inners[i].any()]
        if not pix:
            continue
        pix = np.concatenate(pix)
        if len(pix) < K * 50:
            continue
        rng = np.random.default_rng(seed)
        if len(pix) > 60000:
            pix = pix[rng.choice(len(pix), 60000, replace=False)]
        mu, sd = pix.mean(0), pix.std(0) + 1e-6
        gmm = GaussianMixture(
            n_components=K, covariance_type="full", reg_covar=reg,
            n_init=3, max_iter=200, init_params="kmeans", random_state=seed,
        ).fit((pix - mu) / sd)
        # bileşenleri z (özellik 0) ortalamasına göre parlaktan sönüğe sırala
        order[pid] = np.argsort(-gmm.means_[:, 0])
        for i in idxs:
            if fgs[i].any():
                post[i] = gmm.predict_proba((feats[i][fgs[i]] - mu) / sd).astype(np.float32)
    return post, order


def run(split="val", edge=0.14):
    t0 = time.time()
    X, y, ids = yukle(split)
    X = np.asarray(X, np.float32); y = np.asarray(y, np.uint8)
    pids = _extract_patient_ids(ids)
    N, H, W = X.shape
    patient_idx = {p: [i for i, q in enumerate(pids) if q == p] for p in sorted(set(pids))}

    fgs, inners, feats = [], [], []
    for i in range(N):
        fg, inner = brain_masks(X[i], edge)
        fgs.append(fg); inners.append(inner)
        feats.append(slice_features(X[i], fg, inner) if fg.sum() >= 50
                     else np.zeros((H, W, 4), np.float32))

    Ks = [5, 6, 7]
    regs = [1e-3]
    top_ms = [1, 2]
    thrs = [0.3, 0.5, 0.7, 0.9]
    caps = [0.04, 0.08, 0.15]
    keeps = [1, 2]

    logs, best = [], (-1, None, None)
    for K in Ks:
        for reg in regs:
            post, order = fit_patient_gmms(feats, fgs, inners, patient_idx, K, reg)
            print(f"K={K} reg={reg} fit bitti ({time.time() - t0:.0f}s)", flush=True)
            for m_top in top_ms:
                prob = np.zeros((N, H, W), np.float32)
                for pid, idxs in patient_idx.items():
                    if pid not in order:
                        continue
                    sel = order[pid][:m_top]
                    for i in idxs:
                        if post[i] is not None:
                            prob[i][fgs[i]] = post[i][:, sel].sum(1)
                for thr in thrs:
                    for cap in caps:
                        raw = [threshold_with_area_cap(prob[i], inners[i], thr, cap) for i in range(N)]
                        for keep in keeps:
                            preds = np.stack([postprocess(r, keep) for r in raw])
                            m = evaluate_patient_level(X, y, ids, preds)
                            row = dict(K=K, reg=reg, top_m=m_top, thr=thr,
                                       max_frac=cap, keep_cc=keep, edge_frac=edge, **m)
                            logs.append(row)
                            if m["primary_mean_patient_dice"] > best[0]:
                                best = (m["primary_mean_patient_dice"], row, preds.copy())
                print(f"   top_m={m_top} bitti, en iyi Dice şu an: {best[0]:.3f}", flush=True)

    pd.DataFrame(logs).to_csv(f"v2_grid_{split}_{edge}.csv", index=False)
    old_best = -1
    if Path("best_v2_config.json").exists():
        old_best = json.load(open("best_v2_config.json")).get("primary_mean_patient_dice", -1)
    if best[0] > old_best:
        with open("best_v2_config.json", "w") as f:
            json.dump(best[1], f, indent=2, default=float)
        np.save(f"tahmin_{split}_gmm_v2.npy", best[2])
        print("-> best_v2_config.json güncellendi (en iyi bu çalıştırma)")
    print(json.dumps(best[1], indent=2, default=float))
    diagnose(X, y, best[2], out_png=f"diagnoz_v2_{split}_{edge}.png")
    print(f"Toplam süre: {time.time() - t0:.0f}s")


def run_test():
    """Val'de seçilen ayarı DEĞİŞTİRMEDEN test'e uygula (dürüst sonuç)."""
    cfg = json.load(open("best_v2_config.json"))
    X, y, ids = yukle("test")
    X = np.asarray(X, np.float32); y = np.asarray(y, np.uint8)
    pids = _extract_patient_ids(ids)
    N, H, W = X.shape
    patient_idx = {p: [i for i, q in enumerate(pids) if q == p] for p in sorted(set(pids))}
    fgs, inners, feats = [], [], []
    for i in range(N):
        fg, inner = brain_masks(X[i], cfg.get("edge_frac", 0.14)); fgs.append(fg); inners.append(inner)
        feats.append(slice_features(X[i], fg, inner) if fg.sum() >= 50
                     else np.zeros((H, W, 4), np.float32))
    post, order = fit_patient_gmms(feats, fgs, inners, patient_idx, int(cfg["K"]), cfg["reg"])
    preds = np.zeros((N, H, W), np.uint8)
    for pid, idxs in patient_idx.items():
        if pid not in order:
            continue
        sel = order[pid][: int(cfg["top_m"])]
        for i in idxs:
            if post[i] is None:
                continue
            p = np.zeros((H, W), np.float32)
            p[fgs[i]] = post[i][:, sel].sum(1)
            m = threshold_with_area_cap(p, inners[i], cfg["thr"], cfg["max_frac"])
            preds[i] = postprocess(m, int(cfg["keep_cc"]))
    print(json.dumps(evaluate_patient_level(X, y, ids, preds), indent=2, default=float))
    diagnose(X, y, preds, out_png="diagnoz_test.png")


# ----------------------------------------------------------------------
# 5) YAPISAL SON İŞLEM: yumuşatma + kesit filtresi + 3B bileşen tutarlılığı
# ----------------------------------------------------------------------
def prepare(split, cfg):
    """Veriyi yükle, özellik çıkar, GMM fit et, tümör olasılık haritasını döndür."""
    X, y, ids = yukle(split)
    X = np.asarray(X, np.float32); y = np.asarray(y, np.uint8)
    pids = _extract_patient_ids(ids)
    N, H, W = X.shape
    patient_idx = {p: [i for i, q in enumerate(pids) if q == p] for p in sorted(set(pids))}
    edge = cfg.get("edge_frac", 0.14)
    fgs, inners, feats = [], [], []
    for i in range(N):
        fg, inner = brain_masks(X[i], edge)
        fgs.append(fg); inners.append(inner)
        feats.append(slice_features(X[i], fg, inner) if fg.sum() >= 50
                     else np.zeros((H, W, 4), np.float32))
    post, order = fit_patient_gmms(feats, fgs, inners, patient_idx, int(cfg["K"]), cfg["reg"])
    prob = np.zeros((N, H, W), np.float32)
    for pid, idxs in patient_idx.items():
        if pid not in order:
            continue
        sel = order[pid][: int(cfg["top_m"])]
        for i in idxs:
            if post[i] is not None:
                prob[i][fgs[i]] = post[i][:, sel].sum(1)
    return X, y, ids, prob, inners, patient_idx


def apply_refine(prob, inners, patient_idx, thr, max_frac, keep_cc,
                 smooth, min_brain, cc3d, dilate=0):
    """smooth: olasılık haritası Gauss sigma (0=kapalı)
    min_brain: kesitin beyin alanı, hastanın en büyük kesitinin bu oranından küçükse maske sıfırlanır
    cc3d: >0 ise hasta hacminde, en büyük 3B bileşenin bu oranından küçük bileşenler silinir"""
    N, H, W = prob.shape
    preds = np.zeros((N, H, W), np.uint8)
    for pid, idxs in patient_idx.items():
        areas = np.array([inners[i].sum() for i in idxs])
        amax = max(int(areas.max()), 1)
        for j, i in enumerate(idxs):
            if areas[j] < min_brain * amax:
                continue
            pr = gaussian_filter(prob[i], smooth) if smooth > 0 else prob[i]
            m = threshold_with_area_cap(pr, inners[i], thr, max_frac)
            preds[i] = postprocess(m, keep_cc)
        if cc3d > 0:
            vol = preds[idxs] > 0
            if vol.any():
                lab, _ = label(vol, structure=np.ones((3, 3, 3), bool))
                sizes = np.bincount(lab.ravel()); sizes[0] = 0
                keep = sizes >= cc3d * sizes.max()
                keep[0] = False
                preds[idxs] = keep[lab].astype(np.uint8)
    if dilate > 0:
        for i in range(N):
            if preds[i].any():
                preds[i] = binary_dilation(preds[i] > 0, iterations=int(dilate)).astype(np.uint8)
    return preds


def refine(split="val"):
    cfg = json.load(open("best_v2_config.json"))
    print("Temel ayar:", {k: cfg[k] for k in ("K", "top_m", "thr", "max_frac", "keep_cc", "edge_frac")})
    X, y, ids, prob, inners, patient_idx = prepare(split, cfg)
    best = (-1, None, None)
    rows = []
    for thr in [0.4, 0.5, 0.6, 0.7]:
        for smooth in [1.5, 2.5]:
            for min_brain in [0.0]:
                for cc3d, dil in [(c, d) for c in [0.3, 0.5, 0.7] for d in [0, 1, 2]]:
                    preds = apply_refine(prob, inners, patient_idx, thr, cfg["max_frac"],
                                         int(cfg["keep_cc"]), smooth, min_brain, cc3d, dil)
                    m = evaluate_patient_level(X, y, ids, preds)
                    row = dict(thr=thr, smooth=smooth, min_brain=min_brain, cc3d=cc3d, dilate=dil, **m)
                    rows.append(row)
                    if m["primary_mean_patient_dice"] > best[0]:
                        best = (m["primary_mean_patient_dice"], row, preds.copy())
        print(f"thr={thr} bitti, en iyi Dice şu an: {best[0]:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"refine_grid_{split}.csv", index=False)
    out = dict(cfg)
    out.update({k: best[1][k] for k in ("thr", "smooth", "min_brain", "cc3d", "dilate")})
    out.update({k: v for k, v in best[1].items() if k not in ("thr", "smooth", "min_brain", "cc3d", "dilate")})
    json.dump(out, open("best_v2_refine.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
    diagnose(X, y, best[2], out_png=f"diagnoz_refine_{split}.png")


def run_test2():
    cfg = json.load(open("best_v2_refine.json"))
    X, y, ids, prob, inners, patient_idx = prepare("test", cfg)
    preds = apply_refine(prob, inners, patient_idx, cfg["thr"], cfg["max_frac"],
                         int(cfg["keep_cc"]), cfg["smooth"], cfg["min_brain"], cfg["cc3d"], cfg.get("dilate", 0))
    print(json.dumps(evaluate_patient_level(X, y, ids, preds), indent=2, default=float))
    diagnose(X, y, preds, out_png="diagnoz_test_refine.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "refine":
        refine(sys.argv[2] if len(sys.argv) > 2 else "val")
    elif cmd == "test2":
        run_test2()
    elif cmd == "diagnose":
        X, y, _ = yukle("val")
        diagnose(np.asarray(X, np.float32), np.asarray(y, np.uint8), np.load("tahmin_val_gmm.npy"))
    elif cmd == "test":
        run_test()
    else:
        run(sys.argv[2] if len(sys.argv) > 2 else "val", float(sys.argv[3]) if len(sys.argv) > 3 else 0.14)
