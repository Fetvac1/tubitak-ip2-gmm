"""
olcutler.py - Raporun 2.3 bölümündeki hasta düzeyinde değerlendirme kuralları.

  * Kesit sayımları: TP_s, FP_s, FN_s (piksel)
  * Hasta sayımları: kesit sayımlarının toplamı (kesit Dice'larının ortalaması DEĞİL)
  * Dice_p = 2TP / (2TP + FP + FN),  IoU_p = TP / (TP + FP + FN),  Duy_p = TP / (TP + FN)
  * Payda 0 (hastanın bütün kesitlerinde referans ve tahmin boş) -> Dice = IoU = 1
  * Referansı boş hastada duyarlılık tanımsız (NaN)
  * Birincil ölçüt: referansı pozitif hastaların hasta Dice'larının aritmetik ortalaması
  * Kaçırılan tümörlü kesit oranı: referansı pozitif kesitlerden tahmini tamamen boş olanların oranı
"""
import numpy as np
import pandas as pd


def kesit_sayimlari(y, tahmin):
    """(N,H,W) referans ve tahmin -> kesit başına TP, FP, FN, ref_pozitif, tahmin_pozitif."""
    r = y.astype(bool)
    t = tahmin.astype(bool)
    eks = (1, 2)
    tp = np.count_nonzero(r & t, axis=eks).astype(np.int64)
    t_say = np.count_nonzero(t, axis=eks).astype(np.int64)
    r_say = np.count_nonzero(r, axis=eks).astype(np.int64)
    return {"tp": tp, "fp": t_say - tp, "fn": r_say - tp,
            "ref_poz": r_say > 0, "tah_poz": t_say > 0, "ref_piksel": r_say}


def _oran(pay, payda, bos_deger):
    pay = np.asarray(pay, dtype=np.float64)
    payda = np.asarray(payda, dtype=np.float64)
    out = np.full(pay.shape, bos_deger, dtype=np.float64)
    m = payda > 0
    out[m] = pay[m] / payda[m]
    return out


def hasta_tablosu(say, hasta, kodlar=None):
    """Kesit sayımlarını hasta düzeyinde toplar ve ölçütleri hesaplar."""
    df = pd.DataFrame({"hasta": hasta, "tp": say["tp"], "fp": say["fp"], "fn": say["fn"],
                       "ref_poz": say["ref_poz"], "tah_poz": say["tah_poz"],
                       "ref_piksel": say["ref_piksel"]})
    df["kacirilan"] = df["ref_poz"] & ~df["tah_poz"]
    df["bos_ref_fp_kesit"] = (~df["ref_poz"]) & df["tah_poz"]
    g = df.groupby("hasta", sort=True).agg(
        kesit=("tp", "size"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
        tumorlu_kesit=("ref_poz", "sum"), kacirilan_kesit=("kacirilan", "sum"),
        bos_ref_kesit_fp_olan=("bos_ref_fp_kesit", "sum"),
        etiketli_yuk=("ref_piksel", "sum")).reset_index()
    g["dice"] = _oran(2 * g.tp, 2 * g.tp + g.fp + g.fn, 1.0)
    g["iou"] = _oran(g.tp, g.tp + g.fp + g.fn, 1.0)
    g["duyarlilik"] = _oran(g.tp, g.tp + g.fn, np.nan)
    g["ref_pozitif"] = (g.tp + g.fn) > 0
    if kodlar is not None:
        g.insert(1, "kod", g["hasta"].map(kodlar))
    return g


def dagilim(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "ortalama": None, "medyan": None, "q1": None, "q3": None,
                "min": None, "max": None, "std": None}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(x.size), "ortalama": float(x.mean()), "medyan": float(med),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "min": float(x.min()), "max": float(x.max()),
            "std": float(x.std(ddof=1)) if x.size > 1 else 0.0}


def kesit_duzeyi(say):
    """Kesit bazında Dice/IoU/duyarlılık (referansı pozitif kesitler) ve boş-referans FP."""
    tp, fp, fn = say["tp"], say["fp"], say["fn"]
    poz = say["ref_poz"]
    d = _oran(2 * tp, 2 * tp + fp + fn, 1.0)[poz]
    i = _oran(tp, tp + fp + fn, 1.0)[poz]
    s = _oran(tp, tp + fn, np.nan)[poz]
    bos = ~poz
    return {
        "pozitif_kesit_sayisi": int(poz.sum()),
        "kesit_dice": dagilim(d), "kesit_iou": dagilim(i), "kesit_duyarlilik": dagilim(s),
        "bos_referansli_kesit_sayisi": int(bos.sum()),
        "bos_referansli_kesitte_fp_olan": int((bos & say["tah_poz"]).sum()),
        "bos_referansli_kesit_fp_piksel": int(fp[bos].sum()),
        "bos_referansli_kesit_fp_orani": float((bos & say["tah_poz"]).sum() / bos.sum()) if bos.any() else None,
    }


def ozet(say, hasta):
    """Bir yöntemin bir kümedeki bütün ölçütleri (sözlük)."""
    tab = hasta_tablosu(say, hasta)
    poz = tab[tab.ref_pozitif]
    bos = tab[~tab.ref_pozitif]
    poz_kesit = int(say["ref_poz"].sum())
    kacirilan = int((say["ref_poz"] & ~say["tah_poz"]).sum())
    return {
        "birincil_ortalama_hasta_dice": float(poz.dice.mean()) if len(poz) else None,
        "hasta_dice": dagilim(poz.dice),
        "hasta_iou": dagilim(poz.iou),
        "hasta_duyarlilik": dagilim(poz.duyarlilik),
        "pozitif_referansli_hasta": int(len(poz)),
        "bos_referansli_hasta": int(len(bos)),
        "bos_referansli_hasta_fp_olan": (int((bos.fp > 0).sum()) if len(bos) else "uygulanamaz"),
        "bos_referansli_hasta_fp_piksel": (int(bos.fp.sum()) if len(bos) else "uygulanamaz"),
        "kacirilan_tumorlu_kesit": kacirilan,
        "tumorlu_kesit": poz_kesit,
        "kacirilan_tumorlu_kesit_orani": float(kacirilan / poz_kesit) if poz_kesit else None,
        "kesit_duzeyi": kesit_duzeyi(say),
    }


def hizli_birincil(say, hasta_kod, n_hasta):
    """Grid araması için hızlı birincil ölçüt + yardımcılar (hasta_kod: 0..n_hasta-1)."""
    tp = np.bincount(hasta_kod, weights=say["tp"], minlength=n_hasta)
    fp = np.bincount(hasta_kod, weights=say["fp"], minlength=n_hasta)
    fn = np.bincount(hasta_kod, weights=say["fn"], minlength=n_hasta)
    poz = (tp + fn) > 0
    dice = _oran(2 * tp, 2 * tp + fp + fn, 1.0)
    iou = _oran(tp, tp + fp + fn, 1.0)
    duy = _oran(tp, tp + fn, np.nan)
    pk = say["ref_poz"]
    return {
        "birincil_ortalama_hasta_dice": float(dice[poz].mean()),
        "medyan_hasta_dice": float(np.median(dice[poz])),
        "ortalama_hasta_iou": float(iou[poz].mean()),
        "ortalama_hasta_duyarlilik": float(np.nanmean(duy[poz])),
        "kacirilan_tumorlu_kesit_orani": float((pk & ~say["tah_poz"]).sum() / max(pk.sum(), 1)),
        "bos_ref_kesit_fp_orani": float(((~pk) & say["tah_poz"]).sum() / max((~pk).sum(), 1)),
    }


# ---------------------------------------------------------------------------
# Bootstrap (hasta birimi üzerinden, yüzdelik güven aralığı)
# ---------------------------------------------------------------------------
def bootstrap_indisleri(n, B, tohum):
    return np.random.default_rng(tohum).integers(0, n, size=(B, n))


def yuzdelik_ga(dagitim, guven):
    a = (1.0 - guven) / 2.0
    lo, hi = np.percentile(dagitim, [100 * a, 100 * (1 - a)])
    return [float(lo), float(hi)]


def bootstrap_ortalama(degerler, indisler, guvenler):
    d = np.asarray(degerler, dtype=np.float64)
    ort = d[indisler].mean(axis=1)
    return {f"%{int(g * 100)}": yuzdelik_ga(ort, g) for g in guvenler}


def eslestirilmis_bootstrap_fark(a, b, indisler, guvenler):
    """ortalama(a) - ortalama(b); AYNI hasta yeniden örneklemleri her iki yönteme uygulanır."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    fark = a[indisler].mean(axis=1) - b[indisler].mean(axis=1)
    return {"fark": float(a.mean() - b.mean()),
            **{f"%{int(g * 100)}": yuzdelik_ga(fark, g) for g in guvenler}}
