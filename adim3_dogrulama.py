"""
ADIM 3 - Doğrulama kümesinde yapılandırma seçimi ve DONDURMA (test açılmadan).

Seçilen büyüklükler (rapor İP2):
  * bileşen sayısı K ∈ {2,3,4}
  * varyans alt sınırı ve yakınsama toleransı
  * tümör adayı: en yüksek ortalamalı bileşen (top_m=1) / en yüksek iki bileşen (top_m=2)
  * posterior karar eşiği
  * morfolojik son işlem (kenar bandı r, temizleme)
Seçim ölçütü: doğrulama kümesinde referansı pozitif hastaların ortalama hasta
Dice değeri (en yüksek). Eşitlikte grid sırasında ilk gelen seçilir.

Her kesit için EM, o kesitin ön plan yoğunluklarına AYRI uygulanır; her (K,
alt sınır, tol) için üç k-means başlangıcı çalıştırılır, yakınsayan geçerli
çözümler arasından log-olabilirliği en yüksek olan seçilir.

Ayrıca: başlangıçların karşılaştırılması/kararlılık, yakınsama ve başarısız
çıkarım kayıtları, sabit eşikleme referansının (İP1 kuralı) doğrulamada eşik seçimi.

Çıktılar: sonuclar/dogrulama/  (dondurulmus_ayar.json + .sha256)
Çalıştırma:  python adim3_dogrulama.py
"""
import hashlib
import json
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd

from ip2 import ayarlar as A
from ip2 import hat
from ip2.olcutler import hizli_birincil, kesit_sayimlari, ozet
from ip2.sonislem import acma_kapama, en_buyuk_bilesen, tahmin_uret
from ip2.veri import kume_yukle, on_plan_ve_uzaklik

CIKTI = A.SONUC_KLASORU / "dogrulama"


def _degerlendir_isi(gorev):
    esik, r = gorev
    B = (hat._G["P"] >= esik) & (hat._G["uz"] > r)
    oc = acma_kapama(B)
    adaylar = {"yok": B, "acma_kapama": oc, "acma_kapama_en_buyuk": en_buyuk_bilesen(oc)}
    out = []
    for tem in A.TEMIZLEME_ADAYLARI:
        say = kesit_sayimlari(hat._G["y"], adaylar[tem])
        out.append((esik, r, tem, hizli_birincil(say, hat._G["hk"], hat._G["nh"])))
    return out


def yakinsama_ozeti(uyumlar, em_ayarlari):
    satir = []
    for cfg in em_ayarlari:
        us = [u[cfg] for u in uyumlar]
        neden = pd.Series([u["neden"] for u in us if not u["basarili"]])
        bas_say = {b: {"yakinsadi": 0, "gecersiz": 0, "iter": []} for b in A.BASLANGICLAR}
        ayni = []
        for u in us:
            for b in u["baslangiclar"]:
                if b["gecerli"] and b["yakinsadi"]:
                    bas_say[b["ad"]]["yakinsadi"] += 1
                    bas_say[b["ad"]]["iter"].append(b["n_iter"])
                elif not b["gecerli"]:
                    bas_say[b["ad"]]["gecersiz"] += 1
            ok = [b for b in u["baslangiclar"] if b["gecerli"] and b["yakinsadi"]]
            if len(ok) >= 2:
                ref = ok[0]["ort"]
                ayni.append(all(np.abs(b["ort"] - ref).max() < 1e-4 for b in ok[1:]))
        d = {"K": cfg[0], "varyans_alt_siniri": cfg[1], "tol": cfg[2], "kesit": len(us),
             "basarili_kesit": int(sum(u["basarili"] for u in us)),
             "yetersiz_on_plan": int((neden == "yetersiz_on_plan").sum()),
             "em_basarisiz": int((neden == "gecerli_yakinsayan_cozum_yok").sum()),
             "yetersiz_farkli_deger": int((neden == "yetersiz_farkli_deger").sum()),
             "baslangiclar_ayni_cozum_orani": float(np.mean(ayni)) if ayni else np.nan}
        for b, s in bas_say.items():
            d[f"{b}_yakinsayan"] = s["yakinsadi"]
            d[f"{b}_gecersiz"] = s["gecersiz"]
            d[f"{b}_ort_iter"] = float(np.mean(s["iter"])) if s["iter"] else np.nan
        satir.append(d)
    return pd.DataFrame(satir)


def main():
    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    X, y, ids, hasta = kume_yukle("val")
    yb = y.astype(bool)
    hastalar = sorted(set(hasta.tolist()))
    hk = np.array([hastalar.index(h) for h in hasta])
    print(f"Doğrulama: {X.shape[0]} kesit, {len(hastalar)} hasta", flush=True)

    on_plan, uz = on_plan_ve_uzaklik(X)
    em_ayarlari = hat.em_ayar_listesi()
    onbellek = CIKTI / "uyumlar_val.pkl"
    if onbellek.exists():
        uyumlar = pickle.load(open(onbellek, "rb"))
        print("EM uyumları önbellekten okundu", flush=True)
    else:
        uyumlar = hat.grid_uydur(X, on_plan, em_ayarlari)
        pickle.dump(uyumlar, open(onbellek, "wb"))
    print(f"EM uydurma bitti ({time.time() - t0:.0f} s)", flush=True)

    yak = yakinsama_ozeti(uyumlar, em_ayarlari)
    yak.to_csv(CIKTI / "yakinsama_ve_basarisiz_cikarim.csv", index=False)

    # ------------------------------------------------------------ grid
    gorevler = [(e, r) for e in A.POSTERIOR_ESIK_ADAYLARI for r in A.KENAR_BANDI_ADAYLARI]
    satirlar = []
    for (K, vs, tol) in em_ayarlari:
        us = [u[(K, vs, tol)] for u in uyumlar]
        for top_m in A.TOP_M_ADAYLARI:
            P = hat.olasilik_haritasi(X, on_plan, us, top_m)
            sonuc = hat.paralel_map(_degerlendir_isi, gorevler, paylasilan={
                "P": P, "uz": uz, "y": yb, "hk": hk, "nh": len(hastalar)}, chunksize=1)
            for parca in sonuc:
                for esik, r, tem, m in parca:
                    satirlar.append({"K": K, "varyans_alt_siniri": vs, "tol": tol, "top_m": top_m,
                                     "esik": esik, "kenar_r": r, "temizleme": tem, **m})
            del P
        en = max(s["birincil_ortalama_hasta_dice"] for s in satirlar)
        print(f"K={K} alt_sinir={vs:g} tol={tol:g} bitti ({time.time() - t0:.0f} s), "
              f"en iyi şu an {en:.4f}", flush=True)

    grid = pd.DataFrame(satirlar)
    grid.to_csv(CIKTI / "dogrulama_grid.csv", index=False)
    # Eşitlikte grid sırasındaki ilk satır (kararlı sıralama)
    sec = grid.iloc[grid["birincil_ortalama_hasta_dice"].values.argmax()]
    ayar = {"K": int(sec.K), "varyans_alt_siniri": float(sec.varyans_alt_siniri), "tol": float(sec.tol),
            "top_m": int(sec.top_m), "esik": float(sec.esik), "kenar_r": int(sec.kenar_r),
            "temizleme": str(sec.temizleme)}
    print("SEÇİLEN:", ayar, flush=True)

    # K x top_m özet tablosu
    kt = grid.loc[grid.groupby(["K", "top_m"])["birincil_ortalama_hasta_dice"].idxmax()]
    kt.to_csv(CIKTI / "K_ve_bilesen_secimi_en_iyi.csv", index=False)
    # Son işlemin katkısı (seçilen EM/top_m sabitken)
    alt = grid[(grid.K == ayar["K"]) & (grid.varyans_alt_siniri == ayar["varyans_alt_siniri"])
               & (grid.tol == ayar["tol"]) & (grid.top_m == ayar["top_m"])]
    alt.loc[alt.groupby(["kenar_r", "temizleme"])["birincil_ortalama_hasta_dice"].idxmax()].to_csv(
        CIKTI / "son_islem_katkisi.csv", index=False)

    # ------------------------------------------------------------ seçilen yapılandırma
    us = [u[(ayar["K"], ayar["varyans_alt_siniri"], ayar["tol"])] for u in uyumlar]
    P = hat.olasilik_haritasi(X, on_plan, us, ayar["top_m"])
    T = tahmin_uret(P, uz, ayar["esik"], ayar["kenar_r"], ayar["temizleme"])
    val_ozet = ozet(kesit_sayimlari(y, T), hasta)
    np.save(CIKTI / "tahmin_val_gmm.npy", T.astype(np.uint8))
    np.save(CIKTI / "olasilik_val_gmm.npy", P.astype(np.float32))

    # Başlangıçların karşılaştırılması / kararlılık
    kar = []
    for b in A.BASLANGICLAR:
        Pb = hat.olasilik_haritasi(X, on_plan, us, ayar["top_m"], baslangic=b)
        Tb = tahmin_uret(Pb, uz, ayar["esik"], ayar["kenar_r"], ayar["temizleme"])
        o = ozet(kesit_sayimlari(y, Tb), hasta)
        uyum_d = []
        for i in range(len(T)):
            a, c = T[i], Tb[i]
            pay = a.sum() + c.sum()
            uyum_d.append(1.0 if pay == 0 else 2 * (a & c).sum() / pay)
        kar.append({"baslangic": b,
                    "yakinsayan_gecerli_kesit": int(sum(any(x["ad"] == b and x["gecerli"] and x["yakinsadi"]
                                                            for x in u["baslangiclar"]) for u in us)),
                    "secilen_cozum_bu_baslangic": int(sum(u["basarili"] and u["secilen"]["ad"] == b for u in us)),
                    "birincil_ortalama_hasta_dice": o["birincil_ortalama_hasta_dice"],
                    "medyan_hasta_dice": o["hasta_dice"]["medyan"],
                    "kacirilan_tumorlu_kesit_orani": o["kacirilan_tumorlu_kesit_orani"],
                    "secilen_maske_ile_ortalama_kesit_dice": float(np.mean(uyum_d)),
                    "secilen_maske_ile_tam_ayni_kesit_orani": float(np.mean(np.array(uyum_d) == 1.0))})
    kar = pd.DataFrame(kar)
    kar.loc[len(kar)] = {"baslangic": "en_yuksek_log_olabilirlik (secilen)",
                         "yakinsayan_gecerli_kesit": int(sum(u["basarili"] for u in us)),
                         "secilen_cozum_bu_baslangic": int(sum(u["basarili"] for u in us)),
                         "birincil_ortalama_hasta_dice": val_ozet["birincil_ortalama_hasta_dice"],
                         "medyan_hasta_dice": val_ozet["hasta_dice"]["medyan"],
                         "kacirilan_tumorlu_kesit_orani": val_ozet["kacirilan_tumorlu_kesit_orani"],
                         "secilen_maske_ile_ortalama_kesit_dice": 1.0,
                         "secilen_maske_ile_tam_ayni_kesit_orani": 1.0}
    kar.to_csv(CIKTI / "baslangic_karsilastirmasi.csv", index=False)
    # Log-olabilirlik farkları
    ll_fark = []
    for u in us:
        if not u["basarili"]:
            continue
        for b in u["baslangiclar"]:
            if b["gecerli"] and b["yakinsadi"]:
                ll_fark.append(u["secilen"]["ll"] - b["ll"])
    ll_fark = np.array(ll_fark)

    # ------------------------------------------------------------ sabit eşikleme referansı
    es = []
    for e in A.SABIT_ESIK_ADAYLARI:
        m = hizli_birincil(kesit_sayimlari(y, X >= e), hk, len(hastalar))
        es.append({"esik": e, **m})
    es = pd.DataFrame(es)
    es.to_csv(CIKTI / "sabit_esikleme_grid.csv", index=False)
    es_sec = es.iloc[es.birincil_ortalama_hasta_dice.values.argmax()]

    env = json.load(open(A.SONUC_KLASORU / "envanter" / "envanter.json", encoding="utf-8"))
    donuk = {
        "yontem": "GMM/EM (kesit basina 1B, NumPy/SciPy)",
        "olusturma_zamani": datetime.now().isoformat(timespec="seconds"),
        "secim_olcutu": "dogrulama kumesinde pozitif referansli hastalarin ortalama hasta Dice degeri (en yuksek)",
        "on_plan": {"alfa": A.ON_PLAN_ALFA, "sigma": A.ON_PLAN_SIGMA, "acma_iter": A.ON_PLAN_ACMA_ITER,
                    "min_piksel": A.MIN_ON_PLAN_PIKSEL},
        **ayar,
        "max_iter": A.MAX_ITER, "baslangiclar": list(A.BASLANGICLAR), "kmeans_tohum": A.KMEANS_TOHUM,
        "secim_kurali": "yakinsayan ve gecerli cozumler arasindan en yuksek ortalama log-olabilirlik",
        "basarisiz_cikarim_kurali": "bos tahmin maskesi; kayit altina alinir; degerlendirmeden cikarilmaz",
        "dogrulama_metrikleri": val_ozet,
        "grid_boyutu": int(len(grid)),
        "sabit_esikleme_referansi": {"esik": float(es_sec.esik),
                                     "dogrulama_birincil": float(es_sec.birincil_ortalama_hasta_dice)},
        "dusuk_yuk_esigi_piksel": env["dusuk_tumor_yuku"]["esik_piksel"],
    }
    with open(A.DONDURULMUS_AYAR, "w", encoding="utf-8") as f:
        json.dump(donuk, f, indent=2, ensure_ascii=False)
    ozet_hash = hashlib.sha256(A.DONDURULMUS_AYAR.read_bytes()).hexdigest()
    A.DONDURULMUS_AYAR.with_suffix(".sha256").write_text(ozet_hash + "  dondurulmus_ayar.json\n")

    kararlilik = {
        "secilen_em_ayari": {k: ayar[k] for k in ("K", "varyans_alt_siniri", "tol")},
        "baslangic_karsilastirmasi": kar.to_dict(orient="records"),
        "secilen_ile_diger_baslangiclar_log_olabilirlik_farki": {
            "n": int(ll_fark.size), "sifir_orani(<1e-9)": float(np.mean(ll_fark < 1e-9)),
            "medyan": float(np.median(ll_fark)), "max": float(ll_fark.max())},
        "yakinsama_ozeti_secilen": yak[(yak.K == ayar["K"]) & (yak.varyans_alt_siniri == ayar["varyans_alt_siniri"])
                                       & (yak.tol == ayar["tol"])].to_dict(orient="records")[0],
    }
    with open(CIKTI / "kararlilik.json", "w", encoding="utf-8") as f:
        json.dump(kararlilik, f, indent=2, ensure_ascii=False, default=float)

    print(json.dumps({**ayar, "val_birincil": val_ozet["birincil_ortalama_hasta_dice"],
                      "val_medyan": val_ozet["hasta_dice"]["medyan"],
                      "sabit_esik": float(es_sec.esik),
                      "sabit_esik_val": float(es_sec.birincil_ortalama_hasta_dice)}, indent=2))
    print(f"Dondurulmuş ayar: {A.DONDURULMUS_AYAR}  sha256={ozet_hash}")
    print(f"Toplam süre: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
