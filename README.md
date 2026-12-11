# İP2 — GMM/EM ile Beyin MR (FLAIR) Tümör Bölütleme

TÜBİTAK 2209-A araştırma önerisi *"Beyin MR Görüntülerinde Tümör Bölütleme Yöntemlerinin Hasta Bazlı
Karşılaştırılması ve Model Güvenilirliğinin Değerlendirilmesi"*, **İP2 (GMM/EM ve Bayes posterioru)**.
Sorumlu: Muhammet Emre Arıcı.

Ayrıntılı teknik rapor: [`IP2_GMM_EM_Teknik_Rapor.docx`](IP2_GMM_EM_Teknik_Rapor.docx)

## Sonuçlar (dondurulmuş ayar, test kümesi bir kez açıldı)

| | GMM/EM | Sabit eşikleme (İP1 kuralı, referans) |
|---|---|---|
| Ortalama hasta Dice (birincil) | **0,454** (%95 GA 0,300–0,607) | 0,118 |
| Medyan [Q1; Q3] | 0,486 [0,186; 0,782] | 0,081 |
| Eşleştirilmiş fark (GMM − eşikleme) | 0,337 (%95 GA 0,213–0,459) | |
| Doğrulama ortalama hasta Dice | 0,528 | 0,178 |

Seçilen ayar: K=3, en yüksek ortalamalı bileşen, posterior eşiği 0,75, kenar bandı 25 px,
açma–kapama + en büyük bileşen. Ayrıntı ve sınırlılıklar raporda.

## Öneriye uygunluk (kısa)

| Öneri (İP2 / 2.3 / İP5) | Bu depoda |
|---|---|
| GMM/EM her kesitin ön plan FLAIR yoğunluklarına **ayrı ayrı** | `ip2/hat.py` (kesit başına 1B GMM) |
| Ön plan yalnız MR'dan; arka plan 0 değilse görüntü temelli kural | `adim1_envanter.py` (arka plan sıfır değil → kural eğitimde tanımlandı) |
| K ∈ {2, 3, 4}, her biri ≥ 2 başlangıç, K-means başlangıcı | 3 k-means başlangıcı (`ip2/gmm_em.py`) |
| Yakınsayan + geçerli çözümler içinden en yüksek log-olabilirlik | `gmm_uydur` |
| Varyans alt sınırı ve tolerans doğrulamada | grid: {1e-5, 1e-4, 1e-3} × {1e-3, 1e-5} |
| Bileşenler ortalamaya göre sıralı; en yüksek 1 veya 2 bileşen | `top_m ∈ {1, 2}` |
| Posterior karar eşiği, morfolojik son işlem doğrulamada, testten önce dondurulur | `adim3_dogrulama.py` → `sonuclar/dogrulama/dondurulmus_ayar.json` (+SHA-256) |
| Testte EM yalnız etiketsiz test görüntüsüyle | `adim4_test.py` |
| NumPy/SciPy hesapları referans GMM ile aynı başlangıçta kontrol | `adim2_referans_kontrol.py` (scikit-learn) |
| Geçerli çözüm yoksa boş maske, kayıt, değerlendirmede tutulur | `kesit_cikarim_kayitlari.csv` |
| Hasta düzeyi Dice/IoU/duyarlılık (TP/FP/FN toplanarak), boş maske kuralları | `ip2/olcutler.py` |
| Ortalama, medyan, IQR, n; 2000 hasta bootstrap, %80/%95 GA | `sonuclar/test/ozet.json` |
| Düşük tümör yükü: eğitim pozitif hastalarının 25. yüzdeliği | `adim1_envanter.py` |
| Parlaklık 0,9/1,1; gürültü 0,02/0,05 × 3 tohum | `adim5_dayaniklilik.py` |
| Çıkarım süresi ve bellek | `sonuclar/test/ozet.json → hesaplama` |

## Kurulum

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Veri depoda yoktur: ortak veri paketini (`veri_hazir/`: `X_*.npy`, `y_*.npy`, `ids_*.csv`,
`veri_yukle.py`, `KONTROL_TOPLAMLARI.txt`) proje köküne koyun.

## Çalıştırma (sırayla, proje kökünden)

```bash
python adim1_envanter.py          # veri envanteri, ön plan kuralı, düşük yük eşiği (~1 dk)
python adim2_referans_kontrol.py  # NumPy EM ↔ scikit-learn kontrolü (~1 dk)
python adim3_dogrulama.py         # doğrulamada seçim ve dondurma (~8 dk, çok çekirdekli)
python adim4_test.py              # NİHAİ test — yalnızca bir kez (~1 dk)
python adim5_dayaniklilik.py      # parlaklık/gürültü deneyleri (test)
python adim6_gorseller.py         # şekiller
python rapor/rapor_verisi.py      # rapor içeriği (sayılar sonuç dosyalarından okunur)
npm install --prefix rapor        # bir kez: docx kütüphanesi
node rapor/docx_olustur.js rapor/rapor_verisi.json IP2_GMM_EM_Teknik_Rapor.docx
```

`adim4_test.py` dondurulmuş ayarın SHA-256 özetini denetler, her test erişimini
`sonuclar/test_erisim_kaydi.txt` dosyasına yazar ve ikinci kez yalnızca `--yeniden-uret`
ile çalışır (aynı ayarla birebir aynı sonucu üretir).

## Teslim biçimi (İP5 ortak değerlendirme için)

- `sonuclar/test/tahmin_test_gmm.npy` — `(589, 256, 256)` uint8 {0,1}, satır sırası `X_test.npy` ile aynı
- `sonuclar/test/olasilik_test_gmm.npy` — `(589, 256, 256)` float32, tümör bileşen(ler)inin posterioru
- `sonuclar/dogrulama/tahmin_val_gmm.npy`, `olasilik_val_gmm.npy` — aynı biçimde doğrulama kümesi

(`.npy` dosyaları boyut nedeniyle git'e eklenmez; komutlarla yeniden üretilir.)

## Klasörler

- `ip2/` — kütüphane: `ayarlar.py` (bütün sabitler/tohumlar), `gmm_em.py`, `veri.py`, `hat.py`,
  `sonislem.py`, `olcutler.py`, `bozulma.py`
- `sonuclar/` — envanter, referans kontrol, doğrulama, test, dayanıklılık çıktıları ve şekiller
- `arsiv_onceki_surum/` — öneriye uymayan önceki çalışma (hasta başına 4 öznitelikli GMM, 3B son işlem,
  test kümesinin birden fazla kez görülmesi). Yalnızca kayıt amaçlı tutulur; sonuçları kullanılmaz.

Yazılım araştırma ve eğitim amaçlıdır; tanı veya tedavi kararı üretmez.
