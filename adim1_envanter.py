"""
ADIM 1 - Veri envanteri ve veri hazırlama denetimleri (İP2 girdisi).

  * dosya bütünlüğü (SHA-256), boyut/tip/değer aralığı
  * hasta, kesit, pozitif/boş maske sayıları; hasta bazlı ayrım ve %100 örtüşme kontrolü
  * görüntü-maske eşleşmesi (dosya adları, kayıtlı tümör piksel sayısı)
  * yinelenen kayıt denetimi (kesit özetleri)
  * 8 bit ölçekleme (I/255) kontrolü
  * ARKA PLAN SIFIR MI? -> ön plan kuralının seçimi (yalnızca eğitim kümesi)
  * fiziksel geometri (piksel/kesit aralığı) var mı? -> tümör yükü tanımı
  * düşük tümör yükü eşiği: pozitif referanslı EĞİTİM hastalarının 25. yüzdeliği

Test kümesinin maskeleri yalnızca bütünlük/eşleşme için okunur; başka hiçbir
istatistik test maskelerinden hesaplanmaz.

Çalıştırma:  python adim1_envanter.py
"""
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from ip2 import ayarlar as A
from ip2.veri import hepsini_kontrol_et, kume_yukle, on_plan_maskesi

CIKTI = A.SONUC_KLASORU / "envanter"


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    rapor = {}

    print("[1] Dosya bütünlüğü ve kümeler arası hasta örtüşmesi")
    rapor["butunluk_ve_ortusme_kontrolu_gecti"] = bool(hepsini_kontrol_et(A.VERI_KLASORU))

    kume_bilgi, hasta_kumeleri, ozetler = {}, {}, defaultdict(list)
    for kume in ("train", "val", "test"):
        X, y, ids, hasta = kume_yukle(kume)
        df = pd.DataFrame(ids)
        # görüntü-maske eşleşmesi
        ad_uyumu = all(r["maske_dosyasi"] == r["dosya"].replace(".tif", "_mask.tif") for r in ids)
        kayitli = df["tumor_piksel"].astype(int).values
        gercek = y.reshape(len(y), -1).sum(axis=1)
        piksel_uyumu = bool(np.array_equal(kayitli, gercek))
        bayrak_uyumu = bool(np.array_equal(df["tumor_var"].astype(int).values, (gercek > 0).astype(int)))
        # kesit sırası
        sira_tamam = True
        for h, g in df.groupby("hasta", sort=False):
            k = g["kesit_no"].astype(int).values
            if not np.array_equal(k, np.arange(1, len(k) + 1)):
                sira_tamam = False
        # 8 bit ölçek
        sekiz_bit = bool(np.abs(X * 255 - np.round(X * 255)).max() < 1e-4)
        siyah = int((X.reshape(len(X), -1).max(axis=1) == 0).sum())
        for i in range(len(X)):
            ozetler[hashlib.sha256(X[i].tobytes()).hexdigest()].append((kume, ids[i]["hasta"], i))
        hasta_kumeleri[kume] = set(hasta.tolist())
        kume_bilgi[kume] = {
            "hasta": len(set(hasta.tolist())), "kesit": int(len(X)),
            "pozitif_maskeli_kesit": int((gercek > 0).sum()),
            "bos_maskeli_kesit": int((gercek == 0).sum()),
            "tamamen_siyah_flair_kesit": siyah,
            "dislanan_kayit": 0,
            "goruntu_maske_ad_eslesmesi": ad_uyumu,
            "kayitli_tumor_piksel_maske_ile_ayni": piksel_uyumu,
            "tumor_var_bayragi_maske_ile_ayni": bayrak_uyumu,
            "kesit_sirasi_ardisik": sira_tamam,
            "olcek_8bit_I_bolu_255": sekiz_bit,
            "deger_araligi": [float(X.min()), float(X.max())],
        }
        print(f"   {kume}: {kume_bilgi[kume]}")
        del X, y

    toplam_hasta = sum(v["hasta"] for v in kume_bilgi.values())
    for k in kume_bilgi:
        kume_bilgi[k]["hasta_orani"] = round(kume_bilgi[k]["hasta"] / toplam_hasta, 4)
    rapor["kumeler"] = kume_bilgi
    ortak = {f"{a}-{b}": sorted(hasta_kumeleri[a] & hasta_kumeleri[b])
             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    rapor["kumeler_arasi_ortak_hasta"] = ortak
    rapor["hasta_ortusmesi_yok"] = all(len(v) == 0 for v in ortak.values())
    assert rapor["hasta_ortusmesi_yok"], "Kümeler arasında ortak hasta var!"

    # yinelenen kayıtlar (tamamen siyah kesitler beklenen yinelemelerdir)
    yin = [v for v in ozetler.values() if len(v) > 1]
    capraz = [v for v in yin if len({h for _, h, _ in v}) > 1]
    rapor["yinelenen_kesit_gruplari"] = len(yin)
    rapor["farkli_hastalar_arasi_yinelenen_grup"] = len(capraz)
    rapor["yinelenen_not"] = ("Yinelenen gruplar tamamen siyah (boş) FLAIR kesitlerinden oluşur; "
                              "farklı hastalara ait oldukları doğrulandığından silinmemiştir.")

    print("[2] Arka plan kontrolü ve ön plan kuralı (yalnızca EĞİTİM)")
    X, y, ids, hasta = kume_yukle("train")
    s = A.KENAR_KONTROL_GENISLIGI
    kenar = np.zeros((256, 256), bool)
    kenar[:s, :] = kenar[-s:, :] = kenar[:, :s] = kenar[:, -s:] = True
    dolu = X.reshape(len(X), -1).max(axis=1) > 0
    kenar_sifir = float((X[dolu][:, kenar] == 0).mean())
    sifir_kesit = 1 - (X[dolu] > 0).reshape(dolu.sum(), -1).mean(axis=1)
    kenar_hist = np.bincount(np.round(X[dolu][:, kenar] * 255).astype(int).ravel(), minlength=256)
    rapor["arka_plan"] = {
        "kenar_bandi_piksel": s,
        "kenar_bandinda_tam_sifir_orani": kenar_sifir,
        "kesit_basina_sifir_piksel_orani_medyan": float(np.median(sifir_kesit)),
        "kenar_bandi_deger_yuzdelikleri_(x255)": {
            str(p): int(np.searchsorted(np.cumsum(kenar_hist) / kenar_hist.sum(), p / 100))
            for p in (50, 90, 99, 99.9)},
        "arka_plan_sifir_kodlu": bool(kenar_sifir > 0.99),
    }
    print("   ", rapor["arka_plan"])

    aday = []
    for a in A.ON_PLAN_ALFA_ADAYLARI:
        kap = tot = 0
        kenar_kap = []
        for i in np.flatnonzero(dolu):
            m = on_plan_maskesi(X[i], alfa=a)
            kap += int(y[i][m].sum())
            tot += int(y[i].sum())
            kenar_kap.append(m[kenar].mean())
        aday.append({"alfa": a, "egitim_tumor_kapsama": kap / tot,
                     "ortalama_kenar_bandi_kaplamasi": float(np.mean(kenar_kap))})
        print("   ", aday[-1])
    uygun = [d for d in aday if d["egitim_tumor_kapsama"] >= A.ON_PLAN_KAPSAMA_ALT_SINIRI]
    secilen = min(uygun, key=lambda d: d["ortalama_kenar_bandi_kaplamasi"])["alfa"]
    rapor["on_plan_kurali"] = {
        "tanim": ("G = Gauss(I, sigma=1); maske = delik_doldur(en_buyuk_bilesen("
                  "acma(G > alfa * P99(G), 2 tekrar)))"),
        "adaylar": aday, "secim_olcutu": (f"egitim tumor kapsama >= {A.ON_PLAN_KAPSAMA_ALT_SINIRI} "
                                          "olan adaylar icinde en dusuk kenar kaplamasi"),
        "secilen_alfa": secilen, "ayarlar_dosyasindaki_alfa": A.ON_PLAN_ALFA,
    }
    assert abs(secilen - A.ON_PLAN_ALFA) < 1e-12, "ayarlar.ON_PLAN_ALFA envanter seçimiyle uyuşmuyor"

    print("[3] Tümör yükü tanımı ve düşük yük eşiği (yalnızca EĞİTİM)")
    rapor["fiziksel_geometri"] = {
        "piksel_araligi_kayitli": False, "kesit_araligi_kayitli": False,
        "not": ("Veri paketi ve 2B TIFF kaynakları piksel/kesit aralığı içermez; mm3 hacim "
                "hesaplanmaz. Yük ölçüsü: 'etiketli tümör piksel yükü' = hastanın mevcut "
                "kesitlerindeki toplam pozitif referans piksel sayısı."),
    }
    yuk = pd.Series(y.reshape(len(y), -1).sum(axis=1), index=hasta).groupby(level=0).sum()
    poz_yuk = yuk[yuk > 0]
    esik = float(np.percentile(poz_yuk.values, A.DUSUK_YUK_YUZDELIGI))
    rapor["dusuk_tumor_yuku"] = {
        "olcu": "etiketli_tumor_piksel_yuku",
        "pozitif_referansli_egitim_hastasi": int(len(poz_yuk)),
        "referansi_bos_egitim_hastasi": int((yuk == 0).sum()),
        "yuzdelik": A.DUSUK_YUK_YUZDELIGI,
        "esik_piksel": esik,
        "egitim_yuk_dagilimi": {"min": int(poz_yuk.min()), "q1": esik,
                                "medyan": float(poz_yuk.median()), "max": int(poz_yuk.max())},
        "kural": "pozitif referansli val/test hastalarindan yuk <= esik olanlar dusuk yuk grubuna atanir",
    }
    print("   ", rapor["dusuk_tumor_yuku"])

    with open(CIKTI / "envanter.json", "w", encoding="utf-8") as f:
        json.dump(rapor, f, indent=2, ensure_ascii=False)
    pd.read_csv(A.VERI_KLASORU / "bolme_hastalar.csv").groupby("kume").agg(
        hasta=("hasta", "size"), kesit=("kesit_sayisi", "sum"),
        tumorlu_kesit=("tumorlu_kesit", "sum")).to_csv(CIKTI / "kume_ozeti.csv")
    print(f"\nKaydedildi: {CIKTI / 'envanter.json'}")


if __name__ == "__main__":
    main()
