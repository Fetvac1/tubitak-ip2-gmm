"""
ayarlar.py - İP2 (GMM/EM) deney protokolünün bütün sabitleri.

Buradaki aday listeleri ve tohumlar araştırma önerisindeki (TÜBİTAK 2209-A,
Bölüm 2.2 İP2, 2.3 ve İP5) tanımlara göre önceden belirlenmiştir. Test kümesi
açılmadan önce değiştirilir; test açıldıktan sonra DEĞİŞTİRİLMEZ.
"""
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI_KLASORU = KOK / "veri_hazir"
SONUC_KLASORU = KOK / "sonuclar"
DONDURULMUS_AYAR = SONUC_KLASORU / "dogrulama" / "dondurulmus_ayar.json"
TEST_ERISIM_KAYDI = SONUC_KLASORU / "test_erisim_kaydi.txt"

# ---------------------------------------------------------------------------
# Veri envanteri / ön plan kuralı
# ---------------------------------------------------------------------------
# Rapor (İP2): "Görüntü dışındaki arka planın sıfır yoğunlukla kodlandığı veri
# envanterinde doğrulanırsa, yoğunluğu sıfırdan büyük pikseller ön plan olarak
# kabul edilecektir. Bu koşulun sağlanmadığı durumlarda kullanılacak görüntü
# temelli ön plan belirleme kuralı veri hazırlama aşamasında tanımlanacaktır."
# adim1_envanter.py arka planın sıfır OLMADIĞINI gösterir; bu yüzden aşağıdaki
# görüntü temelli kural kullanılır (yalnızca MR görüntüsünden, maske kullanmadan):
#   1) Gauss yumuşatma (sigma = ON_PLAN_SIGMA)
#   2) eşik = alfa * (yumuşatılmış görüntünün 99. yüzdeliği)
#   3) ikili açma (ON_PLAN_ACMA_ITER tekrar), en büyük bağlı bileşen, delik doldurma
# alfa, eğitim kümesinde ON_PLAN_ALFA_ADAYLARI içinden seçilmiştir
# (adim1_envanter.py, ölçüt: eğitim tümör piksellerini >= %99,95 kapsayan
# adaylar arasında görüntü kenarı kaplaması en düşük olan).
ON_PLAN_SIGMA = 1.0
ON_PLAN_ACMA_ITER = 2
ON_PLAN_ALFA_ADAYLARI = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
ON_PLAN_KAPSAMA_ALT_SINIRI = 0.9995
ON_PLAN_ALFA = 0.12
KENAR_KONTROL_GENISLIGI = 12  # piksel; envanterde arka plan kontrolü için

# Ön planı bu sayıdan az pikselli kesitlerde GMM uydurulmaz (önceden belirlenmiş
# kural): tahmin maskesi boş bırakılır, "başarısız çıkarım" olarak kaydedilir ve
# değerlendirmeden ÇIKARILMAZ.
MIN_ON_PLAN_PIKSEL = 100

# ---------------------------------------------------------------------------
# GMM / EM
# ---------------------------------------------------------------------------
K_ADAYLARI = (2, 3, 4)                         # rapor: 2, 3 ve 4
VARYANS_ALT_SINIR_ADAYLARI = (1e-5, 1e-4, 1e-3)  # [0,1] yoğunluk biriminde
TOLERANS_ADAYLARI = (1e-3, 1e-5)               # ortalama log-olabilirlik değişimi
MAX_ITER = 1000
# Rapor: "en az iki farklı başlangıç", "K-means başlangıcı kullanılacak".
# Her başlangıç bir k-means (Lloyd) çözümüdür; k-means'in kendi tohumlaması farklıdır.
BASLANGICLAR = ("kmeans_kuantil", "kmeans++_t1", "kmeans++_t2")
KMEANS_TOHUM = 2026
KMEANS_MAX_ITER = 300

# Tümör adayı: en yüksek ortalamalı bileşen (1) veya en yüksek iki bileşenin birleşimi (2)
TOP_M_ADAYLARI = (1, 2)
# Seçilen bileşenlerin posterior olasılığı için karar eşiği adayları
POSTERIOR_ESIK_ADAYLARI = tuple(np.round(np.arange(0.50, 0.951, 0.05), 2).tolist())

# Morfolojik son işlem adayları (doğrulamada seçilir, testten önce dondurulur)
#  - kenar bandı r: ön plan maskesinin r piksellik Öklid aşındırması dışında kalan
#    tahminler silinir (r=0: kapalı). Kafatası/kafa derisi halkasını hedefler.
#  - temizleme: yok | acma_kapama (3x3) | acma_kapama_en_buyuk (+ kesitteki en büyük
#    8-bağlı bileşen tutulur)
KENAR_BANDI_ADAYLARI = (0, 5, 10, 15, 20, 25)
TEMIZLEME_ADAYLARI = ("yok", "acma_kapama", "acma_kapama_en_buyuk")

# ---------------------------------------------------------------------------
# Sabit eşikleme (İP1 temel çizgisi; eşleştirilmiş karşılaştırma için referans)
# ---------------------------------------------------------------------------
SABIT_ESIK_ADAYLARI = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2).tolist())

# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------
BOOTSTRAP_N = 2000
BOOTSTRAP_TOHUM = 2026
GUVEN_DUZEYLERI = (0.80, 0.95)
DUSUK_YUK_YUZDELIGI = 25  # pozitif referanslı EĞİTİM hastalarının yük dağılımında

# ---------------------------------------------------------------------------
# Dayanıklılık (yalnızca test, modeller/eşikler yeniden ayarlanmaz)
# ---------------------------------------------------------------------------
PARLAKLIK_CARPANLARI = (0.9, 1.1)
GURULTU_STD = (0.02, 0.05)
GURULTU_TOHUMLARI = (1, 2, 3)
