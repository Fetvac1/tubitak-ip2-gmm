"""
ADIM 2 - NumPy/SciPy GMM/EM uygulamasının referans GMM (scikit-learn
GaussianMixture) ile AYNI başlangıç koşullarında sayısal kontrolü.

  * Örnek kesitler EĞİTİM kümesinden sabit tohumla seçilir (val/test kullanılmaz).
  * Bizim EM, farklı-değer/sayı (ağırlıklı) biçiminde; scikit-learn HAM pikseller
    üzerinde çalışır. Böylece ağırlıklı hesaplamanın piksel düzeyindeki EM ile
    özdeşliği de sınanır.
  * Aynı başlangıç: k-means başlangıcından gelen (pi, mu, sigma^2) scikit-learn'e
    weights_init / means_init / precisions_init olarak verilir.
  * Varyans düzenlileştirme: scikit-learn reg_covar ekler, bizimki alt sınır
    uygular; karşılaştırma bağlayıcı olmayan alt sınır (1e-12) ve reg_covar=0 ile
    yapılır.
  * İki kip: (a) sabit 50 iterasyon (tol=0), (b) tol=1e-5 ile yakınsamaya kadar.

Çalıştırma:  python adim2_referans_kontrol.py
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from ip2 import ayarlar as A
from ip2.gmm_em import em_calistir, kmeans_baslangici, posterior, sikistir
from ip2.veri import kume_yukle, on_plan_maskesi

CIKTI = A.SONUC_KLASORU / "referans_kontrol"
N_KESIT = 30
ALT_SINIR = 1e-12
# 8 bit nicemleme varyansı (1/255)^2/12 = 1.28e-6; bunun çok altındaki varyans,
# bileşenin tek bir yoğunluk değerine çöktüğünü gösterir (dejenere çözüm).
DEJENERE_VARYANS = 1e-8


def sklearn_uydur(x, w0, m0, v0, tol, max_iter):
    g = GaussianMixture(n_components=len(w0), covariance_type="full", tol=tol, reg_covar=0.0,
                        max_iter=max_iter, n_init=1, weights_init=w0, means_init=m0[:, None],
                        precisions_init=(1.0 / v0)[:, None, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        g.fit(x[:, None])
    s = np.argsort(g.means_.ravel())
    return g, g.weights_[s], g.means_.ravel()[s], g.covariances_.ravel()[s]


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    X, y, ids, hasta = kume_yukle("train")
    rng = np.random.default_rng(A.KMEANS_TOHUM)
    dolu = np.flatnonzero(X.reshape(len(X), -1).max(axis=1) > 0)
    secim = np.sort(rng.choice(dolu, N_KESIT, replace=False))

    satirlar = []
    cokme = []
    for i in secim:
        m = on_plan_maskesi(X[i])
        x = X[i][m].astype(np.float64)
        v, c, ters = sikistir(x)
        for K in A.K_ADAYLARI:
            for bas in ("kmeans_kuantil", "kmeans++_t1"):
                p0 = kmeans_baslangici(v, c, K, bas, A.KMEANS_TOHUM, ALT_SINIR)
                if p0 is None:
                    continue
                for kip, tol, mi in (("sabit_50_iter", 0.0, 50), ("yakinsama_tol_1e-5", 1e-5, 1000)):
                    biz = em_calistir(v, c, *p0, tol=tol, max_iter=mi, varyans_alt_siniri=ALT_SINIR)
                    try:
                        g, sw, sm, sv = sklearn_uydur(x, *p0, tol=tol, max_iter=mi)
                    except ValueError:
                        # scikit-learn: tekil/çöken bileşen (varyans -> 0) ile durur
                        cokme.append({"kesit": int(i), "K": K, "baslangic": bas, "kip": kip,
                                      "numpy_gecerli": biz.gecerli, "numpy_neden": biz.neden,
                                      "numpy_min_varyans": (float(biz.var.min()) if biz.gecerli else None)})
                        continue
                    gb = posterior(v, biz.agirlik, biz.ort, biz.var)[ters]
                    s = np.argsort(g.means_.ravel())
                    gs = g.predict_proba(x[:, None])[:, s]
                    ll_sk = float(g.score(x[:, None]))
                    satirlar.append({
                        "kesit": int(i), "K": K, "baslangic": bas, "kip": kip,
                        "piksel": int(x.size), "farkli_deger": int(v.size),
                        "iter_numpy": biz.n_iter, "iter_sklearn": int(g.n_iter_),
                        "yakinsadi_numpy": biz.yakinsadi, "yakinsadi_sklearn": bool(g.converged_),
                        "max_fark_agirlik": float(np.abs(biz.agirlik - sw).max()),
                        "max_fark_ortalama": float(np.abs(biz.ort - sm).max()),
                        "max_fark_varyans": float(np.abs(biz.var - sv).max()),
                        "max_goreli_fark_varyans": float((np.abs(biz.var - sv) / sv).max()),
                        "fark_log_olabilirlik": float(abs(biz.log_olabilirlik - ll_sk)),
                        "max_fark_posterior": float(np.abs(gb - gs).max()),
                        "min_varyans": float(min(biz.var.min(), sv.min())),
                        "dejenere": bool(min(biz.var.min(), sv.min()) < DEJENERE_VARYANS),
                    })
        print(f"kesit {i} tamam", flush=True)

    df = pd.DataFrame(satirlar)
    df.to_csv(CIKTI / "numpy_sklearn_karsilastirma.csv", index=False)
    ozet = {}
    for kip, g_hepsi in df.groupby("kip"):
        g = g_hepsi[~g_hepsi.dejenere]
        ozet[kip] = {
            "karsilastirma_sayisi": int(len(g_hepsi)),
            "dejenere_(cokmus_bilesen)_sayisi": int(g_hepsi.dejenere.sum()),
            "dejenere_olmayan_karsilastirma": int(len(g)),
            "max_fark_agirlik": float(g.max_fark_agirlik.max()),
            "max_fark_ortalama": float(g.max_fark_ortalama.max()),
            "max_fark_varyans": float(g.max_fark_varyans.max()),
            "max_goreli_fark_varyans": float(g.max_goreli_fark_varyans.max()),
            "max_fark_log_olabilirlik": float(g.fark_log_olabilirlik.max()),
            "max_fark_posterior": float(g.max_fark_posterior.max()),
            "iterasyon_sayisi_ayni_orani": float((g.iter_numpy == g.iter_sklearn).mean()),
            "yakinsama_bayragi_ayni_orani": float((g.yakinsadi_numpy == g.yakinsadi_sklearn).mean()),
        }
    sonuc = {
        "aciklama": ("Farklar dejenere olmayan karsilastirmalar uzerindendir. NumPy EM (agirlikli farkli-deger bicimi) ile scikit-learn GaussianMixture "
                     "(ham pikseller) ayni k-means baslangicindan; reg_covar=0, alt sinir=1e-12."),
        "kesit_sayisi": N_KESIT, "kume": "train", "K": list(A.K_ADAYLARI),
        "baslangiclar": ["kmeans_kuantil", "kmeans++_t1"], "ozet": ozet,
        "cokme_nedeniyle_karsilastirilamayan": cokme,
        "cokme_notu": ("Varyans alt siniri baglayici olmadiginda (1e-12) bazi kesitlerde bir bilesen "
                       "tek bir yogunluk degerine coker; scikit-learn bu durumda hata verir. "
                       "Bu, deneylerde varyans alt sinirinin (1e-5..1e-3) gerekcesidir."),
    }
    tol_esik = 1e-8
    sonuc["sayisal_olarak_esdeger_(<1e-8)"] = bool(all(
        o["max_fark_ortalama"] < tol_esik and o["max_fark_agirlik"] < tol_esik
        and o["max_goreli_fark_varyans"] < 1e-6 and o["max_fark_posterior"] < 1e-6
        for o in ozet.values()))
    with open(CIKTI / "ozet.json", "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
