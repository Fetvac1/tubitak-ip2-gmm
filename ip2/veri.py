"""
veri.py - Ortak veri paketinin yüklenmesi, hasta indeksleri ve görüntü temelli
ön plan kuralı.
"""
import sys

import numpy as np
from scipy.ndimage import (binary_fill_holes, binary_opening, distance_transform_edt,
                           gaussian_filter, label)

from . import ayarlar as A

sys.path.insert(0, str(A.VERI_KLASORU))
from veri_yukle import hepsini_kontrol_et, yukle  # noqa: E402,F401


def kume_yukle(kume):
    """(X float32 [0,1], y uint8 {0,1}, ids listesi, hasta dizisi)."""
    X, y, ids = yukle(kume, A.VERI_KLASORU)
    hasta = np.array([r["hasta"] for r in ids])
    return X, y, ids, hasta


def hasta_kodlari(hasta, onek):
    """Hasta kimliklerini yeniden kodlar (rapor: arayüzde kimlikler yeniden kodlanır)."""
    sirali = sorted(set(hasta.tolist()))
    return {h: f"{onek}{i + 1:02d}" for i, h in enumerate(sirali)}


def on_plan_maskesi(img, alfa=A.ON_PLAN_ALFA, sigma=A.ON_PLAN_SIGMA,
                    acma_iter=A.ON_PLAN_ACMA_ITER):
    """Görüntü temelli baş (ön plan) maskesi. Referans maske KULLANILMAZ."""
    sm = gaussian_filter(np.asarray(img, dtype=np.float64), sigma)
    p99 = float(np.percentile(sm, 99))
    if p99 <= 0:
        return np.zeros(img.shape, dtype=bool)
    m = binary_opening(sm > alfa * p99, iterations=acma_iter)
    lab, n = label(m)
    if n == 0:
        return m
    boy = np.bincount(lab.ravel())
    boy[0] = 0
    return binary_fill_holes(lab == boy.argmax())


def on_plan_ve_uzaklik(X, alfa=A.ON_PLAN_ALFA):
    """Bütün kesitler için ön plan maskesi ve ön plan kenarına Öklid uzaklığı."""
    N = X.shape[0]
    on_plan = np.zeros(X.shape, dtype=bool)
    uzaklik = np.zeros(X.shape, dtype=np.float32)
    for i in range(N):
        on_plan[i] = on_plan_maskesi(X[i], alfa)
        if on_plan[i].any():
            uzaklik[i] = distance_transform_edt(on_plan[i])
    return on_plan, uzaklik
