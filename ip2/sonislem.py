"""
sonislem.py - Morfolojik son işlem (doğrulamada seçilir, testten önce dondurulur).

Bütün işlemler kesit başına 2B uygulanır; (N, H, W) yığınlar üzerinde kesitler
arası bağlantı KURULMAZ.
"""
import numpy as np
from scipy.ndimage import label, maximum_filter, minimum_filter

_PENCERE = (1, 3, 3)            # yalnızca kesit içinde 3x3 kare yapı elemanı
_YAPI_8 = np.ones((3, 3), dtype=bool)


def _asindir(b):
    return minimum_filter(b, size=_PENCERE, mode="constant", cval=0)


def _genislet(b):
    return maximum_filter(b, size=_PENCERE, mode="constant", cval=0)


def acma_kapama(B):
    """3x3 kare yapı elemanıyla açma ardından kapama.
    scipy.ndimage.binary_opening/binary_closing (border_value=0) ile özdeştir."""
    b = np.ascontiguousarray(B, dtype=np.uint8)
    acik = _genislet(_asindir(b))
    kapali = _asindir(_genislet(acik))
    return kapali.astype(bool)


def en_buyuk_bilesen(B):
    """Her kesitte yalnızca en büyük 8-bağlı bileşeni tutar."""
    out = np.zeros_like(B, dtype=bool)
    for i in np.flatnonzero(B.reshape(B.shape[0], -1).any(axis=1)):
        lab, n = label(B[i], structure=_YAPI_8)
        if n == 0:
            continue
        boy = np.bincount(lab.ravel())
        boy[0] = 0
        out[i] = lab == boy.argmax()
    return out


def kenar_bandi_uygula(B, uzaklik, r):
    """Ön plan kenarına uzaklığı <= r olan tahminleri siler (r=0: yalnız ön plan içi)."""
    return B & (uzaklik > r)


def temizle(B, yontem):
    if yontem == "yok":
        return B
    if yontem == "acma_kapama":
        return acma_kapama(B)
    if yontem == "acma_kapama_en_buyuk":
        return en_buyuk_bilesen(acma_kapama(B))
    raise ValueError(f"bilinmeyen temizleme: {yontem}")


def tahmin_uret(olasilik, uzaklik, esik, kenar_r, temizleme):
    """olasilik (N,H,W) -> ikili tahmin (N,H,W) bool."""
    B = olasilik >= esik
    B = kenar_bandi_uygula(B, uzaklik, kenar_r)
    return temizle(B, temizleme)
