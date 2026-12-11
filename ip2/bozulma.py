"""
bozulma.py - Önceden belirlenmiş dayanıklılık koşulları (rapor İP5).

Her koşul TEMİZ görüntüye ayrı uygulanır ve sonuç [0,1] aralığına kırpılır.
Gürültü: sıfır ortalamalı Gauss, std [0,1] yoğunluk biriminde; görüntüler
numpy.random.default_rng(tohum).standard_normal(X.shape, dtype=float32) ile
BÜTÜN küme için tek seferde üretilir, böylece aynı tohumla bütün yöntemlere
aynı görüntüler verilir.
"""
import numpy as np

from . import ayarlar as A


def kosullar():
    out = [("temiz", "temiz", None, None)]
    for c in A.PARLAKLIK_CARPANLARI:
        out.append((f"parlaklik_{c}", "parlaklik", c, None))
    for s in A.GURULTU_STD:
        for t in A.GURULTU_TOHUMLARI:
            out.append((f"gurultu_{s}_t{t}", "gurultu", s, t))
    return out


def uygula(X, tur, deger, tohum):
    if tur == "temiz":
        return X
    if tur == "parlaklik":
        return np.clip(X * np.float32(deger), 0.0, 1.0).astype(np.float32)
    if tur == "gurultu":
        rng = np.random.default_rng(tohum)
        n = rng.standard_normal(X.shape, dtype=np.float32) * np.float32(deger)
        return np.clip(X + n, 0.0, 1.0).astype(np.float32)
    raise ValueError(tur)
