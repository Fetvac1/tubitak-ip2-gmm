"""
hat.py - GMM/EM bölütleme hattı: kesit başına uydurma, posterior haritası,
tahmin üretimi ve paralel çalıştırma yardımcıları.

Akış (her kesit AYRI ayrı, yalnızca o kesitin etiketsiz yoğunlukları):
  görüntü -> ön plan maskesi -> ön plan yoğunluklarına GMM/EM (birden çok
  k-means başlangıcı, en yüksek log-olabilirlikli yakınsayan geçerli çözüm)
  -> bileşenler ortalamaya göre sıralı -> en yüksek top_m bileşenin posterior
  toplamı -> eşik -> morfolojik son işlem.
Geçerli çözüm bulunamayan kesitte tahmin BOŞ maske olur, kaydedilir ve
değerlendirmede tutulur.
"""
import multiprocessing as mp
import os
import time
import tracemalloc

import numpy as np

from . import ayarlar as A
from .gmm_em import gmm_uydur, sikistir, tumor_posterioru
from .sonislem import tahmin_uret
from .veri import on_plan_maskesi
from scipy.ndimage import distance_transform_edt

_G = {}


def isci_sayisi():
    return max(1, min(10, (os.cpu_count() or 2) - 1))


def paralel_map(fonk, ogeler, n_isci=None, paylasilan=None, chunksize=4):
    """fork tabanlı havuz; 'paylasilan' sözlüğü işçilere kopyalanmadan aktarılır."""
    _G.clear()
    if paylasilan:
        _G.update(paylasilan)
    n_isci = n_isci or isci_sayisi()
    ogeler = list(ogeler)
    if n_isci == 1:
        return [fonk(o) for o in ogeler]
    ctx = mp.get_context("fork")
    with ctx.Pool(n_isci) as havuz:
        return havuz.map(fonk, ogeler, chunksize=chunksize)


# ---------------------------------------------------------------------------
# Uydurma
# ---------------------------------------------------------------------------
def em_ayar_listesi():
    return [(K, vs, tol) for K in A.K_ADAYLARI
            for vs in A.VARYANS_ALT_SINIR_ADAYLARI for tol in A.TOLERANS_ADAYLARI]


def _uyum_ozeti(uyum):
    """Bir GMMUyumu'nu küçük, seçilebilir (picklable) bir sözlüğe çevirir."""
    bas = []
    for s in uyum.baslangiclar:
        bas.append({"ad": s.baslangic, "gecerli": s.gecerli, "yakinsadi": s.yakinsadi,
                    "n_iter": s.n_iter, "ll": s.log_olabilirlik, "neden": s.neden,
                    "agirlik": s.agirlik, "ort": s.ort, "var": s.var})
    sec = None
    if uyum.basarili:
        s = uyum.secilen
        sec = {"ad": s.baslangic, "agirlik": s.agirlik, "ort": s.ort, "var": s.var,
               "ll": s.log_olabilirlik, "n_iter": s.n_iter}
    return {"basarili": uyum.basarili, "neden": uyum.neden, "secilen": sec, "baslangiclar": bas}


def _grid_kesit_isi(i):
    """Grid için: bir kesitte bütün (K, varyans alt sınırı, tol) ayarlarıyla uydurma."""
    x = _G["X"][i][_G["on_plan"][i]]
    v, c, _ = sikistir(x)
    out = {}
    for (K, vs, tol) in _G["em_ayarlari"]:
        u = gmm_uydur(K=K, varyans_alt_siniri=vs, tol=tol, max_iter=A.MAX_ITER,
                      baslangiclar=A.BASLANGICLAR, tohum=A.KMEANS_TOHUM,
                      min_piksel=A.MIN_ON_PLAN_PIKSEL, sikistirilmis=(v, c),
                      kmeans_max_iter=A.KMEANS_MAX_ITER)
        out[(K, vs, tol)] = _uyum_ozeti(u)
    return out


def grid_uydur(X, on_plan, em_ayarlari=None, n_isci=None):
    em_ayarlari = em_ayarlari or em_ayar_listesi()
    return paralel_map(_grid_kesit_isi, range(X.shape[0]), n_isci,
                       {"X": X, "on_plan": on_plan, "em_ayarlari": em_ayarlari})


def olasilik_haritasi(X, on_plan, uyumlar, top_m, baslangic=None):
    """uyumlar: kesit başına _uyum_ozeti sözlüğü. baslangic verilirse seçilen çözüm
    yerine yalnız o başlangıcın (yakınsamış ve geçerliyse) çözümü kullanılır."""
    N, H, W = X.shape
    P = np.zeros((N, H, W), dtype=np.float32)
    for i, u in enumerate(uyumlar):
        if baslangic is None:
            if not u["basarili"]:
                continue
            p = u["secilen"]
        else:
            p = next((b for b in u["baslangiclar"] if b["ad"] == baslangic
                      and b["gecerli"] and b["yakinsadi"]), None)
            if p is None:
                continue
        m = on_plan[i]
        v, _, ters = sikistir(X[i][m])
        g = _post(v, p, top_m)
        P[i][m] = g[ters].astype(np.float32)
    return P


def _post(v, p, top_m):
    class _S:  # EMSonucu benzeri hafif nesne
        pass
    s = _S()
    s.agirlik, s.ort, s.var = p["agirlik"], p["ort"], p["var"]
    return tumor_posterioru(v, s, top_m)


# ---------------------------------------------------------------------------
# Dondurulmuş ayarla çıkarım (test / dayanıklılık)
# ---------------------------------------------------------------------------
def kesit_cikarim(img, ayar, olc=False):
    """Tek kesit için tam çıkarım. (olasilik, tahmin, kayit) döner."""
    t0 = time.perf_counter()
    if olc:
        tracemalloc.start()
    m = on_plan_maskesi(img)
    H, W = img.shape
    olas = np.zeros((H, W), dtype=np.float32)
    v, c, ters = sikistir(img[m])
    u = gmm_uydur(K=ayar["K"], varyans_alt_siniri=ayar["varyans_alt_siniri"], tol=ayar["tol"],
                  max_iter=A.MAX_ITER, baslangiclar=A.BASLANGICLAR, tohum=A.KMEANS_TOHUM,
                  min_piksel=A.MIN_ON_PLAN_PIKSEL, sikistirilmis=(v, c),
                  kmeans_max_iter=A.KMEANS_MAX_ITER)
    if u.basarili:
        olas[m] = tumor_posterioru(v, u.secilen, ayar["top_m"])[ters].astype(np.float32)
    uz = distance_transform_edt(m).astype(np.float32) if m.any() else np.zeros((H, W), np.float32)
    tah = tahmin_uret(olas[None], uz[None], ayar["esik"], ayar["kenar_r"], ayar["temizleme"])[0]
    kayit = {"on_plan_piksel": int(m.sum()), "farkli_deger": int(len(v)),
             "basarili": u.basarili, "neden": u.neden,
             "secilen_baslangic": u.secilen.baslangic if u.basarili else "",
             "n_iter": u.secilen.n_iter if u.basarili else -1,
             "log_olabilirlik": u.secilen.log_olabilirlik if u.basarili else np.nan,
             "yakinsayan_baslangic": sum(1 for s in u.baslangiclar if s.gecerli and s.yakinsadi),
             "bos_tahmin": not tah.any()}
    if u.basarili:
        for k in range(ayar["K"]):
            kayit[f"ort_{k}"] = float(u.secilen.ort[k])
            kayit[f"var_{k}"] = float(u.secilen.var[k])
            kayit[f"agirlik_{k}"] = float(u.secilen.agirlik[k])
    if olc:
        _, tepe = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        kayit["tepe_bellek_mb"] = tepe / 2 ** 20
    kayit["sure_ms"] = (time.perf_counter() - t0) * 1000
    return olas, tah, kayit


def _cikarim_isi(i):
    return kesit_cikarim(_G["X"][i], _G["ayar"], olc=_G["olc"])


def toplu_cikarim(X, ayar, n_isci=None, olc=False):
    """Bütün kesitler için çıkarım. (olasilik (N,H,W), tahmin (N,H,W) uint8, kayıtlar)"""
    sonuc = paralel_map(_cikarim_isi, range(X.shape[0]), n_isci,
                        {"X": X, "ayar": ayar, "olc": olc})
    P = np.stack([s[0] for s in sonuc])
    T = np.stack([s[1] for s in sonuc]).astype(np.uint8)
    return P, T, [s[2] for s in sonuc]


def sabit_esikleme(X, esik):
    """Sabit eşikleme: yoğunluğu esik'e eşit veya büyük pikseller tümör adayı."""
    return (X >= esik).astype(np.uint8)
