"""
ADIM 4 - Dondurulmuş ayarla NİHAİ TEST değerlendirmesi (tek sefer).

  * dondurulmus_ayar.json yoksa veya SHA-256 özeti tutmuyorsa ÇALIŞMAZ.
  * Her test erişimi sonuclar/test_erisim_kaydi.txt dosyasına yazılır.
  * Daha önce test sonucu üretildiyse yalnızca --yeniden-uret ile çalışır
    (aynı dondurulmuş ayarla birebir aynı sonucu üretir; ayar DEĞİŞTİRİLMEZ).
  * EM her test kesitinde yalnızca o kesitin etiketsiz yoğunluklarıyla çalışır;
    referans maskeler yalnızca tahminler üretildikten sonra ölçüm için okunur.

Raporlananlar: hasta Dice/IoU/duyarlılık (ortalama, medyan, Q1-Q3, n), 2000
hasta bootstrap ile %80/%95 yüzdelik GA, boş referanslı kesit/hasta FP'leri,
kaçırılan tümörlü kesit oranı, kesit düzeyi ölçütler, düşük tümör yükü alt
grubu, başarısız çıkarımlar ve boş tahminler, çıkarım süresi ve bellek,
sabit eşikleme referansıyla eşleştirilmiş bootstrap farkı.

Çalıştırma:  python adim4_test.py
"""
import hashlib
import json
import resource
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from ip2 import ayarlar as A
from ip2 import hat
from ip2.olcutler import (bootstrap_indisleri, bootstrap_ortalama, dagilim,
                          eslestirilmis_bootstrap_fark, hasta_tablosu, kesit_sayimlari, ozet)
from ip2.veri import hasta_kodlari, kume_yukle

CIKTI = A.SONUC_KLASORU / "test"


def dondurulmus_ayari_oku():
    if not A.DONDURULMUS_AYAR.exists():
        sys.exit("HATA: dondurulmus_ayar.json yok. Önce: python adim3_dogrulama.py")
    beklenen = A.DONDURULMUS_AYAR.with_suffix(".sha256").read_text().split()[0]
    gercek = hashlib.sha256(A.DONDURULMUS_AYAR.read_bytes()).hexdigest()
    if beklenen != gercek:
        sys.exit("HATA: dondurulmuş ayar dosyası dondurulduktan sonra değiştirilmiş (SHA-256 tutmuyor).")
    return json.load(open(A.DONDURULMUS_AYAR, encoding="utf-8")), gercek


def alt_grup(tab, maske, indis_tohumu):
    d = tab[maske]
    if len(d) == 0:
        return {"n": 0}
    idx = bootstrap_indisleri(len(d), A.BOOTSTRAP_N, indis_tohumu)
    return {"n": int(len(d)), "kodlar": d["kod"].tolist(),
            "hasta_dice": dagilim(d.dice), "hasta_iou": dagilim(d.iou),
            "hasta_duyarlilik": dagilim(d.duyarlilik),
            "bootstrap_ga_ortalama_dice": bootstrap_ortalama(d.dice.values, idx, A.GUVEN_DUZEYLERI)}


def yontem_raporu(y, T, hasta, kodlar, yuk_esigi, idx):
    say = kesit_sayimlari(y, T)
    o = ozet(say, hasta)
    tab = hasta_tablosu(say, hasta, kodlar)
    poz = tab[tab.ref_pozitif].reset_index(drop=True)
    poz["dusuk_yuk"] = poz.etiketli_yuk <= yuk_esigi
    o["bootstrap_ga_ortalama_hasta_dice"] = bootstrap_ortalama(poz.dice.values, idx, A.GUVEN_DUZEYLERI)
    o["dusuk_tumor_yuku_alt_grubu"] = alt_grup(poz, poz.dusuk_yuk.values, A.BOOTSTRAP_TOHUM + 1)
    o["dusuk_yuk_disi"] = alt_grup(poz, ~poz.dusuk_yuk.values, A.BOOTSTRAP_TOHUM + 2)
    return o, tab, poz


def main():
    ayar, ozet_hash = dondurulmus_ayari_oku()
    CIKTI.mkdir(parents=True, exist_ok=True)
    onceki = (CIKTI / "ozet.json").exists()
    if onceki and "--yeniden-uret" not in sys.argv:
        sys.exit("Test sonucu zaten var (sonuclar/test/ozet.json). Test kümesi yalnızca bir kez açılır. "
                 "Aynı dondurulmuş ayarla yeniden üretmek için: python adim4_test.py --yeniden-uret")
    with open(A.TEST_ERISIM_KAYDI, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}\ttest acildi\tayar_sha256={ozet_hash}"
                f"\t{'yeniden_uretim' if onceki else 'ilk_degerlendirme'}\n")

    X, y, ids, hasta = kume_yukle("test")
    kodlar = hasta_kodlari(hasta, "T")
    print(f"Test: {X.shape[0]} kesit, {len(kodlar)} hasta. Ayar: "
          f"K={ayar['K']} alt_sinir={ayar['varyans_alt_siniri']} tol={ayar['tol']} top_m={ayar['top_m']} "
          f"esik={ayar['esik']} kenar_r={ayar['kenar_r']} temizleme={ayar['temizleme']}", flush=True)

    # --- çıkarım: tek süreç, kesit başına süre ve bellek ölçümüyle
    P, T, kayit = hat.toplu_cikarim(X, ayar, n_isci=1, olc=True)
    kayit = pd.DataFrame(kayit)
    kayit.insert(0, "kod", [kodlar[h] for h in hasta])
    kayit.insert(1, "kesit_no", [int(r["kesit_no"]) for r in ids])
    np.save(CIKTI / "tahmin_test_gmm.npy", T.astype(np.uint8))
    np.save(CIKTI / "olasilik_test_gmm.npy", P.astype(np.float32))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)

    # --- ölçüm (referans maskeler burada okunur)
    idx = bootstrap_indisleri(int(sum(1 for h in set(hasta) if y[hasta == h].any())),
                              A.BOOTSTRAP_N, A.BOOTSTRAP_TOHUM)
    yuk_esigi = ayar["dusuk_yuk_esigi_piksel"]
    gmm, tab_g, poz_g = yontem_raporu(y, T, hasta, kodlar, yuk_esigi, idx)
    T_es = hat.sabit_esikleme(X, ayar["sabit_esikleme_referansi"]["esik"])
    esk, tab_e, poz_e = yontem_raporu(y, T_es, hasta, kodlar, yuk_esigi, idx)
    np.save(CIKTI / "tahmin_test_sabit_esikleme.npy", T_es)
    assert list(poz_g.hasta) == list(poz_e.hasta)
    fark = eslestirilmis_bootstrap_fark(poz_g.dice.values, poz_e.dice.values, idx, A.GUVEN_DUZEYLERI)

    kayit["ref_pozitif"] = y.reshape(len(y), -1).any(axis=1)
    basarisiz = kayit[~kayit.basarili]
    gmm["cikarim_kayitlari"] = {
        "basarisiz_cikarim": int(len(basarisiz)),
        "basarisiz_nedenleri": basarisiz.neden.value_counts().to_dict(),
        "basarisiz_ama_referansi_pozitif_kesit": int(basarisiz.ref_pozitif.sum()),
        "bos_tahmin_kesit": int(kayit.bos_tahmin.sum()),
        "secilen_baslangic_dagilimi": kayit[kayit.basarili].secilen_baslangic.value_counts().to_dict(),
        "tum_baslangiclari_yakinsayan_kesit": int((kayit.yakinsayan_baslangic == len(A.BASLANGICLAR)).sum()),
        "ortalama_em_iterasyon": float(kayit[kayit.basarili].n_iter.mean()),
    }
    gmm["hesaplama"] = {
        "kesit_basina_sure_ms": dagilim(kayit.sure_ms),
        "toplam_sure_s": float(kayit.sure_ms.sum() / 1000),
        "kesit_basina_tepe_bellek_mb_(tracemalloc)": dagilim(kayit.tepe_bellek_mb),
        "surec_tepe_rss_mb_(veri_yukleme_dahil)": float(rss_mb),
        "not": "tek cekirdek, olcum ayni makinede; on plan + EM (3 baslangic) + posterior + son islem dahil",
    }

    # --- düşük yük: doğrulama kümesi (bilgi amaçlı, aynı eşik)
    val_T = np.load(A.SONUC_KLASORU / "dogrulama" / "tahmin_val_gmm.npy")
    Xv, yv, idsv, hv = kume_yukle("val")
    tv = hasta_tablosu(kesit_sayimlari(yv, val_T), hv, hasta_kodlari(hv, "V"))
    tv = tv[tv.ref_pozitif].reset_index(drop=True)
    tv["dusuk_yuk"] = tv.etiketli_yuk <= yuk_esigi
    tv.to_csv(CIKTI.parent / "dogrulama" / "hasta_metrikleri_val.csv", index=False,
              columns=[c for c in tv.columns if c != "hasta"])
    val_dusuk = alt_grup(tv, tv.dusuk_yuk.values, A.BOOTSTRAP_TOHUM + 3)

    sonuc = {
        "olusturma_zamani": datetime.now().isoformat(timespec="seconds"),
        "dondurulmus_ayar_sha256": ozet_hash,
        "ayar": {k: ayar[k] for k in ("K", "varyans_alt_siniri", "tol", "top_m", "esik", "kenar_r",
                                      "temizleme", "baslangiclar")},
        "bootstrap": {"B": A.BOOTSTRAP_N, "tohum": A.BOOTSTRAP_TOHUM, "birim": "hasta",
                      "tur": "yuzdelik", "guven": list(A.GUVEN_DUZEYLERI)},
        "dusuk_yuk_esigi_piksel": yuk_esigi,
        "gmm_em": gmm,
        "sabit_esikleme_referansi": {"esik": ayar["sabit_esikleme_referansi"]["esik"], **esk},
        "eslestirilmis_fark_gmm_eksi_sabit_esikleme": fark,
        "dogrulama_dusuk_yuk_alt_grubu_gmm": val_dusuk,
    }
    with open(CIKTI / "ozet.json", "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False, default=float)

    tablo = poz_g[["kod", "kesit", "tumorlu_kesit", "etiketli_yuk", "dusuk_yuk", "tp", "fp", "fn",
                   "dice", "iou", "duyarlilik", "kacirilan_kesit", "bos_ref_kesit_fp_olan"]].copy()
    tablo["dice_sabit_esikleme"] = poz_e.dice.values
    tablo.to_csv(CIKTI / "hasta_metrikleri.csv", index=False)
    kayit.to_csv(CIKTI / "kesit_cikarim_kayitlari.csv", index=False)
    esleme = pd.DataFrame(sorted(kodlar.items()), columns=["hasta", "kod"])
    esleme.to_csv(A.SONUC_KLASORU / "hasta_kod_eslemesi_test.csv", index=False)

    g = gmm
    print(f"\nGMM/EM  ortalama hasta Dice = {g['birincil_ortalama_hasta_dice']:.4f}  "
          f"medyan {g['hasta_dice']['medyan']:.4f}  IQR [{g['hasta_dice']['q1']:.3f}, {g['hasta_dice']['q3']:.3f}]  "
          f"%95 GA {g['bootstrap_ga_ortalama_hasta_dice']['%95']}")
    print(f"Sabit eşikleme ortalama hasta Dice = {esk['birincil_ortalama_hasta_dice']:.4f}")
    print(f"Fark (GMM - eşikleme) = {fark['fark']:.4f}  %95 GA {fark['%95']}")
    print(f"Kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
