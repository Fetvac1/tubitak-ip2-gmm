"""
ADIM 6 - Rapor görselleri ve araştırma arayüzü için örnek paneller.

Hasta kimlikleri yeniden kodlanmış olarak gösterilir (T01..T16, V01..V16).
Çalıştırma:  python adim6_gorseller.py     (adim3, adim4, adim5 sonrası)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ip2 import ayarlar as A  # noqa: E402
from ip2.veri import hasta_kodlari, kume_yukle  # noqa: E402

CIKTI = A.SONUC_KLASORU / "gorseller"
MAVI, TURUNCU, AQUA = "#257de0", "#f47230", "#00b894"
METIN, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": IKINCIL, "axes.labelcolor": METIN, "xtick.color": IKINCIL,
    "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def sekil_dogrulama():
    g = pd.read_csv(A.SONUC_KLASORU / "dogrulama" / "dogrulama_grid.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    renk = {2: MAVI, 3: TURUNCU, 4: AQUA}
    for j, top_m in enumerate(A.TOP_M_ADAYLARI):
        for K in A.K_ADAYLARI:
            d = g[(g.K == K) & (g.top_m == top_m)].groupby("esik").birincil_ortalama_hasta_dice.max()
            ax[j].plot(d.index, d.values, color=renk[K], lw=2, marker="o", ms=4, label=f"K={K}")
            ax[j].annotate(f"K={K}", (d.index[-1], d.values[-1]), xytext=(4, 0),
                           textcoords="offset points", va="center", color=METIN, fontsize=9)
        ax[j].set_title(["En yüksek ortalamalı bileşen", "En yüksek iki bileşenin birleşimi"][j],
                        fontsize=10, color=METIN)
        ax[j].set_xlabel("Posterior karar eşiği")
    ax[0].set_ylabel("Ortalama hasta Dice (doğrulama)")
    fig.suptitle("Doğrulama: her eşikte (alt sınır, tol, son işlem) üzerinden en iyi değer", fontsize=10, color=IKINCIL)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil1_dogrulama_K_esik.png", bbox_inches="tight")
    plt.close(fig)

    s = pd.read_csv(A.SONUC_KLASORU / "dogrulama" / "son_islem_katkisi.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for tem, r in (("yok", MAVI), ("acma_kapama", TURUNCU), ("acma_kapama_en_buyuk", AQUA)):
        d = s[s.temizleme == tem].sort_values("kenar_r")
        ax.plot(d.kenar_r, d.birincil_ortalama_hasta_dice, color=r, lw=2, marker="o", ms=4,
                label={"yok": "temizleme yok", "acma_kapama": "açma-kapama",
                       "acma_kapama_en_buyuk": "açma-kapama + en büyük bileşen"}[tem])
    ax.set_xlabel("Kenar bandı r (piksel)")
    ax.set_ylabel("Ortalama hasta Dice (doğrulama)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil2_son_islem.png", bbox_inches="tight")
    plt.close(fig)


def sekil_test():
    t = pd.read_csv(A.SONUC_KLASORU / "test" / "hasta_metrikleri.csv").sort_values("dice")
    o = json.load(open(A.SONUC_KLASORU / "test" / "ozet.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(t))
    for yi, (a, b) in enumerate(zip(t.dice, t.dice_sabit_esikleme)):
        ax.plot([b, a], [yi, yi], color=IZGARA, lw=2, zorder=1)
    ax.scatter(t.dice_sabit_esikleme, y, s=40, color=TURUNCU, edgecolor="white", lw=1.5, zorder=2,
               label="Sabit eşikleme (referans)")
    ax.scatter(t.dice, y, s=48, color=MAVI, edgecolor="white", lw=1.5, zorder=3, label="GMM/EM")
    etiket = [f"{k}{' *' if d else ''}" for k, d in zip(t.kod, t.dusuk_yuk)]
    ax.set_yticks(y, etiket)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Hasta düzeyinde Dice (test)")
    g = o["gmm_em"]
    ax.axvline(g["birincil_ortalama_hasta_dice"], color=MAVI, lw=1, ls="--")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("* düşük tümör yükü alt grubu (eğitimden belirlenen eşik)", fontsize=9, color=IKINCIL, loc="left")
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil3_test_hasta_dice.png", bbox_inches="tight")
    plt.close(fig)


def sekil_dayaniklilik():
    d = pd.read_csv(A.SONUC_KLASORU / "dayaniklilik" / "kosul_ozeti.csv")
    sira = ["temiz", "parlaklik_0.9", "parlaklik_1.1", "gurultu_0.02", "gurultu_0.05"]
    ad = {"temiz": "Temiz", "parlaklik_0.9": "Parlaklık ×0,9", "parlaklik_1.1": "Parlaklık ×1,1",
          "gurultu_0.02": "Gürültü σ=0,02", "gurultu_0.05": "Gürültü σ=0,05"}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(sira))
    gen = 0.36
    for j, (yon, renk, et) in enumerate((("gmm_em", MAVI, "GMM/EM"), ("sabit_esikleme", TURUNCU, "Sabit eşikleme"))):
        v = d[d.yontem == yon].set_index("kosul").loc[sira]
        ax.bar(x + (j - 0.5) * (gen + 0.02), v.ortalama_hasta_dice, width=gen, color=renk, label=et)
        for xi, val in zip(x + (j - 0.5) * (gen + 0.02), v.ortalama_hasta_dice):
            ax.text(xi, val + 0.01, f"{val:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=8, color=METIN)
    ax.set_xticks(x, [ad[s] for s in sira])
    ax.set_ylabel("Ortalama hasta Dice (test)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil4_dayaniklilik.png", bbox_inches="tight")
    plt.close(fig)


def panel_test():
    X, y, ids, hasta = kume_yukle("test")
    kod = hasta_kodlari(hasta, "T")
    T = np.load(A.SONUC_KLASORU / "test" / "tahmin_test_gmm.npy")
    P = np.load(A.SONUC_KLASORU / "test" / "olasilik_test_gmm.npy")
    alan = y.reshape(len(y), -1).sum(1)
    tp = (y & T).reshape(len(y), -1).sum(1)
    d = np.where(alan > 0, 2 * tp / np.maximum(alan + T.reshape(len(T), -1).sum(1), 1), np.nan)
    aday = np.flatnonzero(alan > 300)
    sira = aday[np.argsort(d[aday])]
    sec = [sira[-1], sira[int(len(sira) * 0.66)], sira[int(len(sira) * 0.33)], sira[0]]
    fig, ax = plt.subplots(len(sec), 4, figsize=(11, 2.9 * len(sec)))
    for r, i in enumerate(sec):
        ax[r, 0].imshow(X[i], cmap="gray", vmin=0, vmax=1)
        ax[r, 0].set_ylabel(f"{kod[hasta[i]]} / kesit {ids[i]['kesit_no']}\nDice={d[i]:.2f}", fontsize=9)
        ax[r, 1].imshow(X[i], cmap="gray", vmin=0, vmax=1)
        ax[r, 1].contour(y[i], levels=[0.5], colors=[AQUA], linewidths=1.5)
        ax[r, 2].imshow(X[i], cmap="gray", vmin=0, vmax=1)
        if T[i].any():
            ax[r, 2].contour(T[i], levels=[0.5], colors=[TURUNCU], linewidths=1.5)
        im = ax[r, 3].imshow(P[i], cmap="Blues", vmin=0, vmax=1)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
    for c, b in enumerate(["FLAIR (MR)", "Uzman referansı", "GMM/EM tahmini", "Tümör posterioru"]):
        ax[0, c].set_title(b, fontsize=10, color=METIN)
    fig.colorbar(im, ax=ax[:, 3], fraction=0.04, label="P(tümör bileşeni | x)")
    fig.savefig(CIKTI / "sekil5_test_ornek_kesitler.png", bbox_inches="tight")
    plt.close(fig)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    sekil_dogrulama()
    sekil_test()
    sekil_dayaniklilik()
    panel_test()
    print(f"Kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
