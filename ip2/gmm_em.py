"""
gmm_em.py - Tek boyutlu Gauss karışım modeli için NumPy/SciPy ile yazılmış
Beklenti Maksimizasyonu (EM) algoritması ve Bayes posterioru.

Model (bir kesitin ön plan yoğunlukları x_1..x_N için):
    p(x) = sum_k pi_k * N(x | mu_k, sigma_k^2)

E adımı (Bayes posterioru / sorumluluk):
    gamma_nk = pi_k N(x_n|mu_k,sigma_k^2) / sum_j pi_j N(x_n|mu_j,sigma_j^2)
M adımı:
    N_k     = sum_n gamma_nk
    pi_k    = N_k / N
    mu_k    = (1/N_k) sum_n gamma_nk x_n
    sigma_k^2 = max( (1/N_k) sum_n gamma_nk (x_n - mu_k)^2 , varyans_alt_siniri )
Durdurma: ortalama log-olabilirlik L = (1/N) sum_n log p(x_n) ardışık iki
iterasyonda tol'dan az değiştiğinde (scikit-learn ile aynı ölçüt).

Hesaplama ayrıntısı: veri 8 bitlik (k/255) olduğundan bir kesitte en fazla 256
farklı yoğunluk vardır. EM, farklı değerler v_j ve sayıları c_j üzerinde
AĞIRLIKLI olarak çalıştırılır: sum_n f(x_n) = sum_j c_j f(v_j). Bu bir yaklaşım
değildir; piksel düzeyindeki EM ile matematiksel olarak özdeştir
(adim2_referans_kontrol.py ham pikseller üzerinde scikit-learn ile doğrular).
Gürültü eklenmiş görüntülerde değerler neredeyse hep farklıdır; aynı kod
c_j = 1 ile piksel düzeyinde çalışmış olur.
"""
from dataclasses import dataclass, field

import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def sikistir(x):
    """Değerleri (sıralı farklı değerler, sayılar, ters indeks) biçimine getirir."""
    v, ters, c = np.unique(np.asarray(x, dtype=np.float64).ravel(),
                           return_inverse=True, return_counts=True)
    return v, c.astype(np.float64), ters


def _logsumexp_satir(a):
    m = a.max(axis=1)
    return m + np.log(np.exp(a - m[:, None]).sum(axis=1))


def log_bilesen_yogunluklari(v, agirlik, ort, var):
    """log( pi_k N(v_j | mu_k, sigma_k^2) ), boyut (J, K)."""
    return (np.log(agirlik)[None, :]
            - 0.5 * (LOG_2PI + np.log(var))[None, :]
            - 0.5 * (v[:, None] - ort[None, :]) ** 2 / var[None, :])


def ortalama_log_olabilirlik(v, c, agirlik, ort, var):
    lp = log_bilesen_yogunluklari(v, agirlik, ort, var)
    return float(np.dot(c, _logsumexp_satir(lp)) / c.sum())


def posterior(v, agirlik, ort, var):
    """Bayes posterioru gamma_jk, boyut (J, K)."""
    lp = log_bilesen_yogunluklari(v, agirlik, ort, var)
    return np.exp(lp - _logsumexp_satir(lp)[:, None])


# ---------------------------------------------------------------------------
# K-means başlangıcı (ağırlıklı, 1B Lloyd)
# ---------------------------------------------------------------------------
def agirlikli_kuantil(v, c, q):
    cdf = (np.cumsum(c) - 0.5 * c) / c.sum()
    return np.interp(q, cdf, v)


def kmeanspp_merkezleri(v, c, K, rng):
    """Ağırlıklı k-means++ tohumlaması (v farklı değerler, c sayılar)."""
    p = c / c.sum()
    merkezler = [v[rng.choice(len(v), p=p)]]
    d2 = (v - merkezler[0]) ** 2
    for _ in range(1, K):
        w = c * d2
        j = rng.choice(len(v), p=w / w.sum())
        merkezler.append(v[j])
        d2 = np.minimum(d2, (v - v[j]) ** 2)
    return np.sort(np.asarray(merkezler, dtype=np.float64))


def kmeans_1b(v, c, merkezler, max_iter=300):
    """Ağırlıklı Lloyd algoritması. v artan sıralı olmalı. (merkezler, etiket)"""
    K = len(merkezler)
    m = np.sort(np.asarray(merkezler, dtype=np.float64))
    etiket = None
    for _ in range(max_iter):
        sinir = 0.5 * (m[:-1] + m[1:])
        yeni_etiket = np.searchsorted(sinir, v, side="left")
        nk = np.bincount(yeni_etiket, weights=c, minlength=K)
        sk = np.bincount(yeni_etiket, weights=c * v, minlength=K)
        dolu = nk > 0
        m_yeni = m.copy()
        m_yeni[dolu] = sk[dolu] / nk[dolu]
        m_yeni = np.sort(m_yeni)
        if etiket is not None and np.array_equal(yeni_etiket, etiket):
            m = m_yeni
            break
        etiket, m = yeni_etiket, m_yeni
    sinir = 0.5 * (m[:-1] + m[1:])
    etiket = np.searchsorted(sinir, v, side="left")
    return m, etiket


def kmeans_baslangici(v, c, K, ad, tohum, varyans_alt_siniri, max_iter=300):
    """Bir başlangıç adı için k-means çözümünden GMM başlangıç parametreleri.

    ad = "kmeans_kuantil"   : merkezler ağırlıklı kuantillerde (k+0.5)/K
    ad = "kmeans++_t<s>"    : ağırlıklı k-means++ tohumlaması, tohum = tohum + s
    Boş küme oluşursa None döner (geçersiz başlangıç).
    """
    if ad == "kmeans_kuantil":
        m0 = agirlikli_kuantil(v, c, (np.arange(K) + 0.5) / K)
    elif ad.startswith("kmeans++_t"):
        rng = np.random.default_rng(tohum + int(ad.split("_t")[1]))
        m0 = kmeanspp_merkezleri(v, c, K, rng)
    else:
        raise ValueError(f"bilinmeyen başlangıç: {ad}")
    _, etiket = kmeans_1b(v, c, m0, max_iter=max_iter)
    nk = np.bincount(etiket, weights=c, minlength=K)
    if np.any(nk <= 0):
        return None
    N = c.sum()
    ort = np.bincount(etiket, weights=c * v, minlength=K) / nk
    var = np.bincount(etiket, weights=c * (v - ort[etiket]) ** 2, minlength=K) / nk
    var = np.maximum(var, varyans_alt_siniri)
    return nk / N, ort, var


# ---------------------------------------------------------------------------
# EM
# ---------------------------------------------------------------------------
@dataclass
class EMSonucu:
    baslangic: str
    gecerli: bool
    yakinsadi: bool
    n_iter: int
    log_olabilirlik: float          # son parametrelerle ortalama log-olabilirlik
    agirlik: np.ndarray = None      # ortalamaya göre ARTAN sırada
    ort: np.ndarray = None
    var: np.ndarray = None
    neden: str = ""                 # geçersizlik/başarısızlık nedeni
    baslangic_param: tuple = field(default=None, repr=False)


def em_calistir(v, c, agirlik, ort, var, tol, max_iter, varyans_alt_siniri,
                baslangic="?"):
    """Verilen başlangıç parametrelerinden EM. Ağırlıklı veri (v, c)."""
    N = c.sum()
    w, mu, s2 = agirlik.astype(np.float64).copy(), ort.astype(np.float64).copy(), var.astype(np.float64).copy()
    onceki = -np.inf
    yakinsadi = False
    it = 0
    for it in range(1, max_iter + 1):
        # E adımı
        lp = log_bilesen_yogunluklari(v, w, mu, s2)
        ln = _logsumexp_satir(lp)
        ll = float(np.dot(c, ln) / N)
        if not np.isfinite(ll):
            return EMSonucu(baslangic, False, False, it, -np.inf, neden="sonlu_olmayan_olabilirlik")
        gamma = np.exp(lp - ln[:, None])
        # M adımı
        cg = c[:, None] * gamma
        nk = cg.sum(axis=0)
        if np.any(nk <= 0):
            return EMSonucu(baslangic, False, False, it, -np.inf, neden="bos_bilesen")
        w = nk / N
        mu = (cg * v[:, None]).sum(axis=0) / nk
        s2 = np.maximum((cg * (v[:, None] - mu[None, :]) ** 2).sum(axis=0) / nk, varyans_alt_siniri)
        if abs(ll - onceki) < tol:
            yakinsadi = True
            break
        onceki = ll

    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(s2))):
        return EMSonucu(baslangic, False, yakinsadi, it, -np.inf, neden="sonlu_olmayan_parametre")
    # Geçerlilik: her bileşen en az bir piksel karşılığı kütle taşımalı
    if np.any(w * N < 1.0) or np.any(s2 <= 0):
        return EMSonucu(baslangic, False, yakinsadi, it, -np.inf, neden="dejenere_bilesen")
    sira = np.argsort(mu, kind="stable")
    w, mu, s2 = w[sira], mu[sira], s2[sira]
    son_ll = ortalama_log_olabilirlik(v, c, w, mu, s2)
    return EMSonucu(baslangic, True, yakinsadi, it, son_ll, w, mu, s2,
                    neden="" if yakinsadi else "yakinsamadi")


@dataclass
class GMMUyumu:
    basarili: bool
    secilen: EMSonucu = None
    baslangiclar: list = field(default_factory=list)
    neden: str = ""


def gmm_uydur(x=None, K=3, varyans_alt_siniri=1e-4, tol=1e-3, max_iter=1000,
              baslangiclar=("kmeans_kuantil", "kmeans++_t1"), tohum=2026,
              min_piksel=100, sikistirilmis=None, kmeans_max_iter=300):
    """Bir kesitin ön plan yoğunluklarına GMM uydurur.

    Her başlangıç için EM çalıştırılır; YAKINSAYAN ve GEÇERLİ çözümler arasından
    ortalama log-olabilirliği en yüksek olan seçilir. Hiçbiri yoksa basarili=False.
    """
    if sikistirilmis is None:
        v, c, _ = sikistir(x)
    else:
        v, c = sikistirilmis
    N = c.sum() if len(c) else 0
    if N < min_piksel:
        return GMMUyumu(False, neden="yetersiz_on_plan")
    if len(v) < K:
        return GMMUyumu(False, neden="yetersiz_farkli_deger")

    sonuclar = []
    for ad in baslangiclar:
        p0 = kmeans_baslangici(v, c, K, ad, tohum, varyans_alt_siniri, kmeans_max_iter)
        if p0 is None:
            sonuclar.append(EMSonucu(ad, False, False, 0, -np.inf, neden="bos_kmeans_kumesi"))
            continue
        s = em_calistir(v, c, *p0, tol=tol, max_iter=max_iter,
                        varyans_alt_siniri=varyans_alt_siniri, baslangic=ad)
        s.baslangic_param = p0
        sonuclar.append(s)

    adaylar = [s for s in sonuclar if s.gecerli and s.yakinsadi]
    if not adaylar:
        return GMMUyumu(False, None, sonuclar, neden="gecerli_yakinsayan_cozum_yok")
    en_iyi = adaylar[0]
    for s in adaylar[1:]:
        if s.log_olabilirlik > en_iyi.log_olabilirlik:
            en_iyi = s
    return GMMUyumu(True, en_iyi, sonuclar)


def tumor_posterioru(v, sonuc: EMSonucu, top_m):
    """Ortalaması en yüksek top_m bileşenin posterior toplamı (J,)."""
    g = posterior(v, sonuc.agirlik, sonuc.ort, sonuc.var)
    return g[:, -top_m:].sum(axis=1)
