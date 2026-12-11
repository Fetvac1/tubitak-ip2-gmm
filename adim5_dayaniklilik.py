"""
ADIM 5 - Dayanıklılık deneyleri (zorunlu ikincil deney, yalnızca test kümesi).

Koşullar (rapor İP5): parlaklık x0.9 ve x1.1; sıfır ortalamalı Gauss gürültüsü
std 0.02 ve 0.05 ([0,1] biriminde), her biri üç sabit tohumla. Her koşul temiz
görüntüye ayrı uygulanır ve [0,1]'e kırpılır. Referans maskeler değiştirilmez,
yöntem yeniden ayarlanmaz, eşikler yeniden seçilmez (dondurulmuş ayar).
Gürültü tohumlarının hasta sonuçları önce HASTA İÇİNDE ortalanır; tekrarlı
bozulmalar bağımsız hasta sayılmaz.

Çalıştırma:  python adim5_dayaniklilik.py          (önce adim4_test.py)
             python adim5_dayaniklilik.py --teshis  (gürültü etkisinin teşhisi; ayar değişmez)
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from ip2 import ayarlar as A
from ip2 import hat
from ip2.bozulma import kosullar, uygula
from ip2.olcutler import (bootstrap_indisleri, eslestirilmis_bootstrap_fark, hasta_tablosu,
                          kesit_sayimlari)
from ip2.veri import hasta_kodlari, kume_yukle
from adim4_test import dondurulmus_ayari_oku

CIKTI = A.SONUC_KLASORU / "dayaniklilik"


def hasta_sonuclari(y, T, hasta, kodlar):
    say = kesit_sayimlari(y, T)
    tab = hasta_tablosu(say, hasta, kodlar)
    tab = tab[tab.ref_pozitif]
    bos = ~say["ref_poz"]
    return tab[["kod", "dice", "iou", "duyarlilik", "kacirilan_kesit", "tumorlu_kesit"]], {
        "kacirilan_tumorlu_kesit_orani": float((say["ref_poz"] & ~say["tah_poz"]).sum() / say["ref_poz"].sum()),
        "bos_ref_kesit_fp_orani": float((bos & say["tah_poz"]).sum() / bos.sum()),
    }


def gurultu_teshisi(std=0.05, tohum=1, n_kesit=40, min_tumor=2000):
    """Gürültünün GMM/EM'i neden etkilediğini açıklayan betimsel teşhis (dondurulmuş ayar)."""
    ayar, _ = dondurulmus_ayari_oku()
    X, y, _, _ = kume_yukle("test")
    Xn = uygula(X, "gurultu", std, tohum)
    idx = np.flatnonzero(y.reshape(len(y), -1).sum(1) > min_tumor)[:n_kesit]
    s = {k: [] for k in ("on_plan_t", "on_plan_g", "tahmin_t", "tahmin_g", "ort_t", "ort_g", "sd_t", "sd_g")}
    from ip2.veri import on_plan_maskesi
    for i in idx:
        s["on_plan_t"].append(int(on_plan_maskesi(X[i]).sum()))
        s["on_plan_g"].append(int(on_plan_maskesi(Xn[i]).sum()))
        _, t0, k0 = hat.kesit_cikarim(X[i], ayar)
        _, t1, k1 = hat.kesit_cikarim(Xn[i], ayar)
        s["tahmin_t"].append(int(t0.sum())); s["tahmin_g"].append(int(t1.sum()))
        en = ayar["K"] - 1
        s["ort_t"].append(k0[f"ort_{en}"]); s["ort_g"].append(k1[f"ort_{en}"])
        s["sd_t"].append(k0[f"var_{en}"] ** 0.5); s["sd_g"].append(k1[f"var_{en}"] ** 0.5)
    out = {"kosul": f"gurultu std={std} tohum={tohum}", "kesit_secimi": f"tumor alani > {min_tumor} piksel olan ilk {len(idx)} test kesiti",
           "on_plan_alan_medyan": [float(np.median(s["on_plan_t"])), float(np.median(s["on_plan_g"]))],
           "tahmin_alan_medyan": [float(np.median(s["tahmin_t"])), float(np.median(s["tahmin_g"]))],
           "en_parlak_bilesen_ortalama": [float(np.mean(s["ort_t"])), float(np.mean(s["ort_g"]))],
           "en_parlak_bilesen_std": [float(np.mean(s["sd_t"])), float(np.mean(s["sd_g"]))],
           "not": "her cift [temiz, gurultulu]"}
    CIKTI.mkdir(parents=True, exist_ok=True)
    with open(CIKTI / "gurultu_teshisi.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    ayar, ozet_hash = dondurulmus_ayari_oku()
    if not (A.SONUC_KLASORU / "test" / "ozet.json").exists():
        sys.exit("Önce nihai test değerlendirmesi: python adim4_test.py")
    CIKTI.mkdir(parents=True, exist_ok=True)
    X, y, ids, hasta = kume_yukle("test")
    kodlar = hasta_kodlari(hasta, "T")
    t0 = time.time()
    satirlar, kesit_ozet = [], []
    for ad, tur, deger, tohum in kosullar():
        Xc = uygula(X, tur, deger, tohum)
        for yontem in ("gmm_em", "sabit_esikleme"):
            if yontem == "gmm_em":
                if tur == "temiz":
                    T = np.load(A.SONUC_KLASORU / "test" / "tahmin_test_gmm.npy")
                    kay = pd.read_csv(A.SONUC_KLASORU / "test" / "kesit_cikarim_kayitlari.csv")
                    bas = int((~kay.basarili).sum())
                else:
                    _, T, kay = hat.toplu_cikarim(Xc, ayar)
                    bas = int(sum(not k["basarili"] for k in kay))
            else:
                T = hat.sabit_esikleme(Xc, ayar["sabit_esikleme_referansi"]["esik"])
                bas = 0
            tab, ek = hasta_sonuclari(y, T, hasta, kodlar)
            tab = tab.assign(kosul=ad, tur=tur, deger=deger, tohum=tohum, yontem=yontem)
            satirlar.append(tab)
            kesit_ozet.append({"kosul": ad, "tur": tur, "deger": deger, "tohum": tohum, "yontem": yontem,
                               "basarisiz_cikarim": bas, **ek})
        print(f"{ad} bitti ({time.time() - t0:.0f} s)", flush=True)

    uzun = pd.concat(satirlar, ignore_index=True)
    uzun.to_csv(CIKTI / "hasta_kosul_sonuclari.csv", index=False)
    kesit_df = pd.DataFrame(kesit_ozet)
    kesit_df.to_csv(CIKTI / "kesit_duzeyi_kosul_ozeti.csv", index=False)

    # koşul düzeyi: tohumlar hasta içinde ortalanır
    uzun["kosul_grubu"] = np.where(uzun.tur == "gurultu", "gurultu_" + uzun.deger.astype(str),
                                   uzun.kosul)
    hasta_ort = uzun.groupby(["yontem", "kosul_grubu", "kod"], sort=False)[["dice", "iou", "duyarlilik"]].mean().reset_index()
    kodlar_sirali = sorted(hasta_ort.kod.unique())
    idx = bootstrap_indisleri(len(kodlar_sirali), A.BOOTSTRAP_N, A.BOOTSTRAP_TOHUM)
    ozet_satir = []
    for yontem, g in hasta_ort.groupby("yontem", sort=False):
        temiz = g[g.kosul_grubu == "temiz"].set_index("kod").loc[kodlar_sirali]
        for kg, gg in g.groupby("kosul_grubu", sort=False):
            gg = gg.set_index("kod").loc[kodlar_sirali]
            fark = eslestirilmis_bootstrap_fark(gg.dice.values, temiz.dice.values, idx, A.GUVEN_DUZEYLERI)
            ks = kesit_df[(kesit_df.yontem == yontem) & (
                (kesit_df.kosul == kg) | (kesit_df.tur.eq("gurultu") & ("gurultu_" + kesit_df.deger.astype(str)).eq(kg)))]
            ozet_satir.append({
                "yontem": yontem, "kosul": kg, "n_hasta": len(gg),
                "ortalama_hasta_dice": float(gg.dice.mean()), "medyan_hasta_dice": float(gg.dice.median()),
                "ortalama_hasta_iou": float(gg.iou.mean()), "ortalama_hasta_duyarlilik": float(gg.duyarlilik.mean()),
                "temize_gore_dice_farki": fark["fark"], "fark_ga_80": fark["%80"], "fark_ga_95": fark["%95"],
                "kacirilan_tumorlu_kesit_orani": float(ks.kacirilan_tumorlu_kesit_orani.mean()),
                "bos_ref_kesit_fp_orani": float(ks.bos_ref_kesit_fp_orani.mean()),
                "basarisiz_cikarim_(tohum_ortalamasi)": float(ks.basarisiz_cikarim.mean()),
            })
    oz = pd.DataFrame(ozet_satir)
    oz.to_csv(CIKTI / "kosul_ozeti.csv", index=False)
    with open(CIKTI / "ozet.json", "w", encoding="utf-8") as f:
        json.dump({"dondurulmus_ayar_sha256": ozet_hash,
                   "kosullar": [k[0] for k in kosullar()],
                   "gurultu_uretimi": "numpy default_rng(tohum).standard_normal(X.shape, float32) * std; clip [0,1]",
                   "ozet": oz.to_dict(orient="records")}, f, indent=2, ensure_ascii=False, default=float)
    print(oz[["yontem", "kosul", "ortalama_hasta_dice", "temize_gore_dice_farki", "fark_ga_95"]].to_string())


if __name__ == "__main__":
    if "--teshis" in sys.argv:
        gurultu_teshisi()
    else:
        main()
