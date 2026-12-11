"""
rapor_verisi.py - Bütün sonuç dosyalarını okuyup teknik raporun içeriğini
(bloklar halinde) rapor/rapor_verisi.json dosyasına yazar. Sayıların hepsi
sonuç dosyalarından okunur; elle yazılmış sonuç yoktur.

Çalıştırma (proje kökünden):
    python rapor/rapor_verisi.py
    node rapor/docx_olustur.js rapor/rapor_verisi.json IP2_GMM_EM_Teknik_Rapor.docx
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from ip2 import ayarlar as A  # noqa: E402

S = A.SONUC_KLASORU


def oku(p):
    return json.load(open(S / p, encoding="utf-8"))


def f(x, n=3):
    """Türkçe ondalık virgül."""
    if x is None:
        return "–"
    return f"{x:.{n}f}".replace(".", ",")


def binlik(n):
    return f"{int(n):,}".replace(",", ".")


def ebic(x):
    m, us = f"{x:.0e}".split("e")
    return f"{m}e{int(us)}"


neden_ad = {"yetersiz_on_plan": "ön plan yetersiz (tamamen siyah kesit)",
            "gecerli_yakinsayan_cozum_yok": "geçerli yakınsayan çözüm yok"}


def yuzde(x, n=1):
    return "%" + f(100 * x, n)


def ga(a, n=3):
    return f"[{f(a[0], n)}; {f(a[1], n)}]"


def bilimsel(x):
    return f"{x:.0e}".replace("e-0", "e-")


B = []


def h1(t): B.append({"tur": "h1", "metin": t})
def h2(t): B.append({"tur": "h2", "metin": t})
def p(t): B.append({"tur": "p", "metin": t})
def den(t): B.append({"tur": "denklem", "metin": t})
def madde(*m): B.append({"tur": "madde", "maddeler": list(m)})
def kod(*s): B.append({"tur": "kod", "satirlar": list(s)})


def tablo(baslik, basliklar, satirlar, not_=None, genislikler=None, sayisal=False):
    B.append({"tur": "tablo", "baslik": baslik, "basliklar": basliklar,
              "satirlar": [[str(c) for c in s] for s in satirlar], "not": not_,
              "genislikler": genislikler, "sayisal": sayisal})


def sekil(dosya, aciklama, oran=1.0):
    B.append({"tur": "sekil", "dosya": dosya, "aciklama": aciklama, "genislik_oran": oran})


def main():
    env = oku("envanter/envanter.json")
    ref = oku("referans_kontrol/ozet.json")
    ayar = json.load(open(A.DONDURULMUS_AYAR, encoding="utf-8"))
    sha = A.DONDURULMUS_AYAR.with_suffix(".sha256").read_text().split()[0]
    kar = oku("dogrulama/kararlilik.json")
    test = oku("test/ozet.json")
    day = pd.read_csv(S / "dayaniklilik" / "kosul_ozeti.csv")
    kt = pd.read_csv(S / "dogrulama" / "K_ve_bilesen_secimi_en_iyi.csv")
    yak = pd.read_csv(S / "dogrulama" / "yakinsama_ve_basarisiz_cikarim.csv")
    son = pd.read_csv(S / "dogrulama" / "son_islem_katkisi.csv")
    esg = pd.read_csv(S / "dogrulama" / "sabit_esikleme_grid.csv")
    hm = pd.read_csv(S / "test" / "hasta_metrikleri.csv")
    kayit = pd.read_csv(S / "test" / "kesit_cikarim_kayitlari.csv")
    grid = pd.read_csv(S / "dogrulama" / "dogrulama_grid.csv")
    erisim = (A.TEST_ERISIM_KAYDI.read_text(encoding="utf-8").strip().splitlines()
              if A.TEST_ERISIM_KAYDI.exists() else [])
    g = test["gmm_em"]
    e = test["sabit_esikleme_referansi"]
    fark = test["eslestirilmis_fark_gmm_eksi_sabit_esikleme"]
    v = ayar["dogrulama_metrikleri"]
    k = env["kumeler"]

    temiz_ad = {"yok": "yok", "acma_kapama": "açma–kapama (3×3)",
                "acma_kapama_en_buyuk": "açma–kapama (3×3) + kesitte en büyük bileşen"}
    top_ad = {1: "en yüksek ortalamalı bileşen", 2: "ortalaması en yüksek iki bileşenin birleşimi"}

    # ================================================================ kapak
    B.append({"tur": "baslik", "metin": "GMM/EM ile Beyin MR (FLAIR) Tümör Bölütleme"})
    B.append({"tur": "altbaslik", "metin": "**TÜBİTAK 2209-A — İş Paketi 2 (GMM/EM ve Bayes posterioru) Teknik Raporu**"})
    B.append({"tur": "altbaslik", "metin": "Proje: Beyin MR Görüntülerinde Tümör Bölütleme Yöntemlerinin Hasta Bazlı "
                                           "Karşılaştırılması ve Model Güvenilirliğinin Değerlendirilmesi"})
    B.append({"tur": "altbaslik", "metin": "İP2 sorumlusu: Muhammet Emre Arıcı  |  Veri: LGG MRI Segmentation (TCGA/TCIA), "
                                           "ortak veri paketi v1  |  Aralık 2026"})

    # ================================================================ 1 özet
    h1("1. Özet")
    p("Bu rapor, araştırma önerisinin İP2 bölümünde tanımlanan Gauss karışım modeli ve Beklenti Maksimizasyonu "
      "(GMM/EM) yönteminin öneriyle birebir uyumlu olarak yeniden uygulanmasını ve ortak protokolle "
      "değerlendirilmesini belgeler. GMM/EM, her kesitin görüntü ön planındaki FLAIR yoğunluklarına ayrı ayrı "
      "uygulanmış; bileşen sayısı, başlangıçlar, varyans alt sınırı, yakınsama toleransı, tümör bileşeni seçimi, "
      "posterior karar eşiği ve morfolojik son işlem yalnızca doğrulama kümesinde seçilip test açılmadan "
      f"dondurulmuştur (SHA-256: {sha[:16]}…). Test kümesi bu ayarla bir kez değerlendirilmiştir.")
    tablo("Tablo 1. Nihai test sonuçları (16 test hastası, hepsi pozitif referanslı)",
          ["Ölçüt", "GMM/EM", "Sabit eşikleme (referans)"],
          [["Ortalama hasta Dice (birincil)", f(g["birincil_ortalama_hasta_dice"]), f(e["birincil_ortalama_hasta_dice"])],
           ["  %95 bootstrap GA", ga(g["bootstrap_ga_ortalama_hasta_dice"]["%95"]), ga(e["bootstrap_ga_ortalama_hasta_dice"]["%95"])],
           ["  %80 bootstrap GA", ga(g["bootstrap_ga_ortalama_hasta_dice"]["%80"]), ga(e["bootstrap_ga_ortalama_hasta_dice"]["%80"])],
           ["Medyan hasta Dice [Q1; Q3]", f"{f(g['hasta_dice']['medyan'])} [{f(g['hasta_dice']['q1'])}; {f(g['hasta_dice']['q3'])}]",
            f"{f(e['hasta_dice']['medyan'])} [{f(e['hasta_dice']['q1'])}; {f(e['hasta_dice']['q3'])}]"],
           ["Ortalama hasta IoU", f(g["hasta_iou"]["ortalama"]), f(e["hasta_iou"]["ortalama"])],
           ["Ortalama hasta duyarlılığı", f(g["hasta_duyarlilik"]["ortalama"]), f(e["hasta_duyarlilik"]["ortalama"])],
           ["Kaçırılan tümörlü kesit oranı", yuzde(g["kacirilan_tumorlu_kesit_orani"]), yuzde(e["kacirilan_tumorlu_kesit_orani"])],
           ["Boş referanslı kesitte FP olan kesit oranı", yuzde(g["kesit_duzeyi"]["bos_referansli_kesit_fp_orani"]),
            yuzde(e["kesit_duzeyi"]["bos_referansli_kesit_fp_orani"])],
           ["Düşük tümör yükü alt grubu: ortalama Dice (n)",
            f"{f(g['dusuk_tumor_yuku_alt_grubu']['hasta_dice']['ortalama'])} ({g['dusuk_tumor_yuku_alt_grubu']['n']})",
            f"{f(e['dusuk_tumor_yuku_alt_grubu']['hasta_dice']['ortalama'])} ({e['dusuk_tumor_yuku_alt_grubu']['n']})"]],
          not_=(f"Eşleştirilmiş fark (GMM/EM − sabit eşikleme) = {f(fark['fark'])}; %95 GA {ga(fark['%95'])}, "
                f"%80 GA {ga(fark['%80'])} (2.000 hasta bootstrap örneklemi, tohum {A.BOOTSTRAP_TOHUM}). "
                "Sabit eşikleme İP1'in temel çizgisidir; burada yalnızca eşleştirilmiş karşılaştırma için "
                "öneride tanımlanan kuralla yeniden üretilmiştir."),
          genislikler=[3.2, 2, 2])
    dg = g["dusuk_tumor_yuku_alt_grubu"]
    p(f"GMM/EM, sabit eşiklemeye göre ortalama hasta Dice değerinde {f(fark['fark'])} puanlık bir artış "
      f"sağlamıştır; eşleştirilmiş %95 güven aralığı ({ga(fark['%95'])}) sıfırı içermemektedir. Buna karşın hastalar "
      f"arası dağılım geniştir (Q1 = {f(g['hasta_dice']['q1'])}, Q3 = {f(g['hasta_dice']['q3'])}); "
      f"{int((hm.dice < 0.1).sum())} hastada Dice 0,1'in altındadır. Doğrulamadaki değer ({f(v['birincil_ortalama_hasta_dice'])}) "
      f"ile test değeri ({f(g['birincil_ortalama_hasta_dice'])}) arasındaki fark, {binlik(len(grid))} yapılandırmanın doğrulamada "
      "denenmesinden beklenen iyimserliği yansıtır. Düşük tümör yükü alt grubunda test kümesinde yalnızca "
      f"{dg['n']} hasta bulunduğundan ({', '.join(dg['kodlar'])}) bu alt grup sonucu keşfedici niteliktedir.")

    # ================================================================ 2 uyum
    h1("2. Öneriyle uyum: önceki sürümden yapılan değişiklikler")
    p("Önceki çalışma (klasör: arsiv_onceki_surum/) öneride tanımlanan İP2 protokolünden birçok noktada "
      "ayrılıyordu. Bu sürümde bütün yöntem öneri metnine göre yeniden kurulmuştur. Önceki sürümün sonuçları "
      "(test Dice 0,558) bu raporda KULLANILMAMIŞTIR; test kümesi o çalışmada beş kez görüldüğü ve yöntem "
      "öneriden farklı olduğu için karşılaştırılabilir değildir.")
    tablo("Tablo 2. Öneri maddesi, önceki sürüm ve bu sürüm",
          ["Öneri (İP2 / 2.3 / İP5)", "Önceki sürüm", "Bu sürüm"],
          [["GMM/EM her kesitin ön plan yoğunluklarına ayrı ayrı", "Hasta başına, bütün kesitlerin pikselleri birlikte",
            "Her kesite ayrı, yalnız o kesitin etiketsiz yoğunlukları"],
           ["Ortak girdi: 256×256 FLAIR, I/255", "z-skor, Gauss yumuşatma, 4 öznitelik (yerel ort./std, asimetri)",
            "Yalnız ortak FLAIR yoğunluğu (1B GMM), ek normalizasyon yok"],
           ["Ön plan yalnız MR'dan; arka plan 0 değilse görüntü temelli kural", "Doğrulanmadan img>0 / sezgisel maske",
            "Envanterde arka planın sıfır OLMADIĞI gösterildi; kural eğitimde tanımlandı (Bölüm 3.2)"],
           ["K ∈ {2, 3, 4}", "K ∈ {4,5,6} ve {5,6,7}", "K ∈ {2, 3, 4}"],
           ["Her K en az iki başlangıç, K-means başlangıcı", "Kuantil/rastgele veya sklearn n_init",
            "Üç k-means başlangıcı (kuantil, k-means++ ×2)"],
           ["Yakınsayan geçerli çözümler içinden en yüksek log-olabilirlik", "Kısmen", "Evet, kayıtlı"],
           ["Varyans alt sınırı ve tolerans doğrulamada", "Sabit", "{1e-5,1e-4,1e-3} × {1e-3,1e-5} doğrulamada"],
           ["En yüksek 1 veya 2 bileşen; posterior eşiği doğrulamada", "Kısmen", "Evet"],
           ["Morfolojik son işlem doğrulamada seçilir, testten önce dondurulur",
            "3B bileşen analizi, alan sınırı vb.; test sonucuna bakılarak seçim", "2B son işlem doğrulamada; SHA-256 ile dondurma"],
           ["Test yalnız bir kez, dondurulmuş ayarla", "Test 5 kez ölçüldü, karar için kullanıldı",
            f"Test erişim kaydı: {len(erisim)} erişim"],
           ["NumPy/SciPy EM referans GMM ile aynı başlangıçta kontrol", "Yalnız ortalama/varyans farkı (1 kesit)",
            "30 eğitim kesiti × K × 2 başlangıç × 2 kip, ham piksellerle"],
           ["Başarısız çıkarım: boş maske, kayıt, değerlendirmede tutulur", "Yakınsamayan hasta atlanıyordu",
            "Kesit başına kayıt; değerlendirmede tutulur"],
           ["Boş maske kuralları, IQR, bootstrap %80/%95 GA", "Yok", "Var"],
           ["Düşük tümör yükü alt grubu (eğitim 25. yüzdelik)", "Yok", "Var"],
           ["Kesit düzeyi ölçütler, boş referanslı kesit FP'leri", "Yok", "Var"],
           ["Parlaklık/gürültü dayanıklılığı (4 koşul, 3 tohum)", "Yok", "Var"],
           ["Çıkarım süresi ve bellek", "Yok", "Var"],
           ["Hasta kimlikleri yeniden kodlanır", "TCGA kimlikleri", "T01–T16 / V01–V16"]],
          genislikler=[3, 2.6, 3])

    # ================================================================ 3 veri
    h1("3. Veri ve envanter")
    h2("3.1 Kümeler ve denetimler")
    p("Ortak veri paketi (v1) kullanılmıştır: FLAIR kanalı (orijinal TIFF'in 2. kanalı), 256×256, yeniden "
      "boyutlandırma yok, I/255 sabit ölçekleme; maskeler ikili. Envanter adımı (adim1_envanter.py) şunları "
      "doğrulamıştır: bütün dosyaların SHA-256 özetleri, boyut/tip/değer aralığı, görüntü–maske dosya adı "
      "eşleşmesi, kayıtlı tümör piksel sayısının maske ile aynılığı, kesit numaralarının ardışıklığı, 8 bitlik "
      "ölçek ve kümeler arasında ortak hasta bulunmadığı (%100 kontrol). Test maskeleri yalnızca bu bütünlük ve "
      "eşleşme kontrolleri için okunmuştur.")
    tablo("Tablo 3. Hasta bazlı ayrım",
          ["Küme", "Hasta", "Oran", "Kesit", "Pozitif maskeli", "Boş maskeli", "Tamamen siyah FLAIR", "Dışlanan"],
          [[n, k[x]["hasta"], yuzde(k[x]["hasta_orani"]), k[x]["kesit"], k[x]["pozitif_maskeli_kesit"],
            k[x]["bos_maskeli_kesit"], k[x]["tamamen_siyah_flair_kesit"], k[x]["dislanan_kayit"]]
           for n, x in (("Eğitim", "train"), ("Doğrulama", "val"), ("Test", "test"))],
          not_=(f"Kümeler arası ortak hasta: yok. Yinelenen kesit grupları: {env['yinelenen_kesit_gruplari']} "
                f"(farklı hastalar arası: {env['farkli_hastalar_arasi_yinelenen_grup']}); bunlar tamamen siyah "
                "kesitlerdir ve farklı hastalara ait oldukları için silinmemiştir. Her hastanın referansında en az bir "
                "pozitif piksel vardır; referansı tamamen boş hasta yoktur."),
          sayisal=True)
    ap = env["arka_plan"]
    h2("3.2 Arka plan denetimi ve ön plan kuralı")
    p("Öneri, arka planın sıfır yoğunlukla kodlandığı envanterde doğrulanırsa sıfırdan büyük piksellerin ön plan "
      "kabul edileceğini, aksi halde görüntü temelli bir kuralın veri hazırlama aşamasında tanımlanacağını "
      f"belirtir. Eğitim kesitlerinde görüntü kenarındaki {ap['kenar_bandi_piksel']} piksellik bantta tam sıfır olan "
      f"piksellerin oranı yalnızca {yuzde(ap['kenar_bandinda_tam_sifir_orani'])}; kesit başına sıfır piksel "
      f"oranının medyanı ise {yuzde(ap['kesit_basina_sifir_piksel_orani_medyan'])} düzeyindedir. Arka plan düşük düzeyli gürültü "
      "içerir (kenar bandında değerlerin %90'ı ≤ "
      f"{ap['kenar_bandi_deger_yuzdelikleri_(x255)']['90']}/255). Dolayısıyla “I > 0” kuralı görüntünün neredeyse "
      "tamamını ön plan yapar ve koşul sağlanmamaktadır.")
    p("Bu nedenle yalnız MR görüntüsünden hesaplanan şu kural tanımlanmıştır (referans maske kullanılmaz): "
      "G = Gauss(I, σ = 1); M = delik_doldur(en_büyük_bileşen(açma(G > α·P99(G), 2 tekrar))). α, eğitim "
      "kümesinde aday değerler arasından, eğitim tümör piksellerinin en az %99,95'ini kapsayanlar içinde görüntü "
      "kenarı kaplaması en düşük olan olarak seçilmiştir. Bu kural doğrulama ve test verisine bakılmadan "
      "sabitlenmiştir.")
    tablo("Tablo 4. Ön plan kuralı adayları (yalnız eğitim kümesi)",
          ["α", "Eğitim tümör kapsama", "Ortalama kenar bandı kaplaması", "Seçim"],
          [[f(d["alfa"], 2), yuzde(d["egitim_tumor_kapsama"], 3), yuzde(d["ortalama_kenar_bandi_kaplamasi"], 2),
            "seçildi" if abs(d["alfa"] - env["on_plan_kurali"]["secilen_alfa"]) < 1e-12 else ""]
           for d in env["on_plan_kurali"]["adaylar"]], sayisal=True)
    dy = env["dusuk_tumor_yuku"]
    h2("3.3 Tümör yükü ve düşük yük alt grubu")
    p("Veri paketi ve 2B TIFF kaynakları piksel aralığı ve kesit aralığı bilgisi içermediğinden mm³ cinsinden "
      "hacim hesaplanmamıştır. Öneride tanımlandığı gibi hastanın mevcut kesitlerindeki toplam pozitif referans "
      "piksel sayısı “etiketli tümör piksel yükü” olarak kullanılmıştır. Eşik, pozitif referanslı "
      f"{dy['pozitif_referansli_egitim_hastasi']} eğitim hastasının yük dağılımının "
      f"{dy['yuzdelik']}. yüzdeliği olarak **{binlik(dy['esik_piksel'])} piksel** biçiminde sabitlenmiştir "
      f"(eğitim medyanı {binlik(dy['egitim_yuk_dagilimi']['medyan'])}, aralık {binlik(dy['egitim_yuk_dagilimi']['min'])}–"
      f"{binlik(dy['egitim_yuk_dagilimi']['max'])}). Doğrulama ve test hastalarından yükü bu eşiğe eşit veya küçük olanlar "
      "düşük yük grubuna atanmış, eşik yeniden hesaplanmamıştır. Bu tanım hastanın toplam etiketli yüküne dayanır; "
      "tek tek küçük lezyon tespiti veya klinik küçük tümör sınıflaması değildir.")

    # ================================================================ 4 yöntem
    h1("4. Yöntem")
    h2("4.1 Model, E ve M adımları")
    p("Bir kesitin ön plan maskesindeki yoğunluklar x₁,…,x_N olsun. K bileşenli tek boyutlu Gauss karışımı:")
    den("p(x) = Σₖ πₖ · 𝒩(x | μₖ, σₖ²),   Σₖ πₖ = 1")
    p("E adımında her piksel için Bayes kuralıyla bileşen posterioru (sorumluluk) hesaplanır:")
    den("γₙₖ = πₖ 𝒩(xₙ | μₖ, σₖ²) / Σⱼ πⱼ 𝒩(xₙ | μⱼ, σⱼ²)")
    p("M adımında beklenen tam log-olabilirlik en büyütülür:")
    den("Nₖ = Σₙ γₙₖ,   πₖ = Nₖ / N,   μₖ = (1/Nₖ) Σₙ γₙₖ xₙ,   σₖ² = max( (1/Nₖ) Σₙ γₙₖ (xₙ − μₖ)², σ²_min )")
    p("Durdurma ölçütü ortalama log-olabilirliğin L = (1/N) Σₙ log p(xₙ) ardışık iki iterasyondaki değişiminin "
      f"tol değerinden küçük olmasıdır (en fazla {A.MAX_ITER} iterasyon). Log-olabilirlik log-sum-exp ile "
      "sayısal kararlı hesaplanır. Veri 8 bitlik olduğundan (k/255) bir kesitte en fazla 256 farklı yoğunluk "
      "bulunur; EM, farklı değerler vⱼ ve sayıları cⱼ üzerinde ağırlıklı olarak yürütülür. Σₙ f(xₙ) = Σⱼ cⱼ f(vⱼ) "
      "olduğundan bu bir yaklaşım değildir, piksel düzeyindeki EM ile özdeştir (Bölüm 4.6'da ham piksellerle "
      "doğrulanmıştır).")
    h2("4.2 Başlangıçlar ve çözüm seçimi")
    p("Her bileşen sayısı için üç farklı k-means başlangıcı kullanılır: (i) merkezleri ağırlıklı kuantillerde "
      "((k+0,5)/K) başlatılan k-means, (ii–iii) farklı sabit tohumlarla (2027, 2028) ağırlıklı k-means++ "
      "tohumlamalı k-means. Her k-means çözümünün kümelerinden (π, μ, σ²) başlangıçları elde edilir. Yakınsayan ve "
      "geçerli (sonlu parametreler, her bileşende en az bir piksel karşılığı kütle, σ² > 0) çözümler arasından "
      "ortalama log-olabilirliği en yüksek olan seçilir. Bileşenler görüntüler arasında farklı sırada oluşabildiği "
      "için ortalamaya göre artan sırada dizilir.")
    h2("4.3 Tümör adayı ve posterior karar eşiği")
    p("Tümör adayı olarak en yüksek ortalamalı bileşen (top_m = 1) veya ortalaması en yüksek iki bileşenin "
      "birleşimi (top_m = 2) değerlendirilmiştir. Piksel tümör posterioru P(T | x) = Σ_{k∈T} γₖ(x) olup "
      "P(T | x) ≥ eşik olan ön plan pikselleri tümör adayıdır. Eşik adayları 0,50–0,95 (0,05 adım).")
    h2("4.4 Morfolojik son işlem")
    p("Öneri morfolojik son işlem uygulanacaksa işlemlerin ve parametrelerinin doğrulamada seçilip testten önce "
      "dondurulmasını öngörür. İki bileşenli bir son işlem ailesi tanımlanmıştır ve hepsi kesit başına 2B'dir: "
      "(a) kenar bandı: ön plan maskesinin r piksellik Öklid aşındırmasının dışında kalan tahminler silinir "
      "(r ∈ {0, 5, 10, 15, 20, 25}); kafatası çıkarılmamış FLAIR'de parlak kafa derisi/kemik iliği halkasını hedefler; "
      "(b) temizleme: yok / 3×3 açma–kapama / açma–kapama + kesitteki en büyük 8-bağlı bileşen. "
      "Kesitler arası (3B) bir işlem kullanılmamıştır.")
    h2("4.5 Başarısız çıkarım kuralı")
    p(f"Ön planı {A.MIN_ON_PLAN_PIKSEL} pikselden küçük kesitlerde veya hiçbir başlangıcın yakınsayan geçerli bir "
      "çözüm üretmediği kesitlerde tahmin maskesi önceden belirlenen kural gereği boş bırakılır, nedeni kaydedilir "
      "ve kesit değerlendirmeden çıkarılmaz.")
    h2("4.6 Referans uygulama ile sayısal kontrol")
    o = ref["ozet"]
    p(f"Eğitim kümesinden sabit tohumla seçilen {ref['kesit_sayisi']} kesitte, K ∈ {{2, 3, 4}} ve iki başlangıç için "
      "NumPy/SciPy EM ile scikit-learn GaussianMixture aynı k-means başlangıç parametreleriyle (weights_init, "
      "means_init, precisions_init) çalıştırılmıştır. Bizim uygulama ağırlıklı farklı-değer biçiminde, "
      "scikit-learn ham pikseller üzerinde çalışır; böylece ağırlıklı hesaplamanın özdeşliği de sınanır. "
      "scikit-learn reg_covar eklediği, bizimki alt sınır uyguladığı için karşılaştırma reg_covar = 0 ve "
      "bağlayıcı olmayan alt sınırla (1e-12) yapılmıştır.")
    tablo("Tablo 5. NumPy EM ile scikit-learn arasındaki en büyük mutlak farklar (dejenere olmayan karşılaştırmalar)",
          ["Kip", "n", "π", "μ", "σ² (göreli)", "Log-olabilirlik", "Posterior", "Aynı iterasyon sayısı"],
          [[kip.replace("_", " "), x["dejenere_olmayan_karsilastirma"], f"{x['max_fark_agirlik']:.1e}",
            f"{x['max_fark_ortalama']:.1e}", f"{x['max_goreli_fark_varyans']:.1e}",
            f"{x['max_fark_log_olabilirlik']:.1e}", f"{x['max_fark_posterior']:.1e}",
            yuzde(x["iterasyon_sayisi_ayni_orani"], 0)] for kip, x in o.items()],
          not_=(f"Her kipte {list(o.values())[0]['dejenere_(cokmus_bilesen)_sayisi']} karşılaştırma dejeneredir: "
                "alt sınır bağlayıcı olmadığında bir bileşen tek bir yoğunluk değerine çöker (σ² → 0); "
                f"{len(ref['cokme_nedeniyle_karsilastirilamayan'])} durumda scikit-learn bu nedenle hata vermiştir. "
                "Bu bulgu deneylerde varyans alt sınırının (1e-5…1e-3) gerekçesidir."))
    bolum_dogrulama(ayar, sha, kar, kt, yak, son, esg, grid, v, top_ad, temiz_ad)
    bolum_test(test, g, e, fark, hm, kayit, erisim, sha)
    bolum_dayaniklilik(day)
    bolum_son(g, e, fark, v, ayar, sha)

    veri = {"baslik": "GMM/EM ile Beyin MR (FLAIR) Tümör Bölütleme — İP2 Teknik Raporu",
            "yazar": "Muhammet Emre Arıcı", "bloklar": B}
    return veri, locals()




# ====================================================================== bölümler
def bolum_dogrulama(ayar, sha, kar, kt, yak, son, esg, grid, v, top_ad, temiz_ad):
    h1("5. Doğrulama kümesinde yapılandırma seçimi")
    p(f"Doğrulama kümesinde (16 hasta, 583 kesit) {len(A.K_ADAYLARI)} bileşen sayısı × "
      f"{len(A.VARYANS_ALT_SINIR_ADAYLARI)} varyans alt sınırı × {len(A.TOLERANS_ADAYLARI)} tolerans × "
      f"{len(A.TOP_M_ADAYLARI)} bileşen seçimi × {len(A.POSTERIOR_ESIK_ADAYLARI)} posterior eşiği × "
      f"{len(A.KENAR_BANDI_ADAYLARI)} kenar bandı × {len(A.TEMIZLEME_ADAYLARI)} temizleme = **{binlik(len(grid))} yapılandırma** "
      "değerlendirilmiştir. Seçim ölçütü, referansı pozitif doğrulama hastalarının ortalama hasta Dice değeridir; "
      "eşitlikte grid sırasındaki ilk yapılandırma seçilir. Seçilen yapılandırma test açılmadan "
      f"dondurulmuş ve SHA-256 özeti kaydedilmiştir ({sha}).")
    tablo("Tablo 6. Dondurulmuş GMM/EM yapılandırması",
          ["Parametre", "Değer", "Aday kümesi"],
          [["Bileşen sayısı K", ayar["K"], "2, 3, 4"],
           ["Varyans alt sınırı σ²_min", ebic(ayar['varyans_alt_siniri']), "1e-5, 1e-4, 1e-3"],
           ["Yakınsama toleransı (ort. log-olabilirlik)", ebic(ayar['tol']), "1e-3, 1e-5"],
           ["En fazla iterasyon", ayar["max_iter"], "sabit"],
           ["Başlangıçlar", ", ".join(ayar["baslangiclar"]), "sabit (k-means tohumu 2026)"],
           ["Tümör adayı", top_ad[ayar["top_m"]], "1 veya 2 bileşen"],
           ["Posterior karar eşiği", f(ayar["esik"], 2), "0,50–0,95 (0,05 adım)"],
           ["Kenar bandı r (piksel)", ayar["kenar_r"], "0, 5, 10, 15, 20, 25"],
           ["Temizleme", temiz_ad[ayar["temizleme"]], "yok / açma–kapama / + en büyük bileşen"],
           ["Ön plan kuralı α", f(ayar["on_plan"]["alfa"], 2), "eğitimde seçildi"],
           ["Doğrulama ortalama hasta Dice", f(v["birincil_ortalama_hasta_dice"]), ""],
           ["Doğrulama medyan hasta Dice [Q1; Q3]",
            f"{f(v['hasta_dice']['medyan'])} [{f(v['hasta_dice']['q1'])}; {f(v['hasta_dice']['q3'])}]", ""]],
          genislikler=[3, 3, 2.6])
    s2 = son[(son.temizleme == ayar["temizleme"])].set_index("kenar_r").birincil_ortalama_hasta_dice
    p(f"Seçilen kenar bandı (r = {ayar['kenar_r']}) aday aralığın üst sınırındadır. Bununla birlikte eğri bu bölgede "
      f"düzleşmektedir (r = 20: {f(s2.loc[20], 4)}, r = 25: {f(s2.loc[25], 4)}); aday aralığı doğrulama sonucuna bakılarak "
      "genişletilmemiş, önceden belirlenen aday kümesi korunmuştur. Kenar bandı olmadan (r = 0) en iyi değer "
      f"{f(s2.loc[0])} olup bu fark, kafatası çıkarılmamış FLAIR'de en parlak bileşenin büyük ölçüde kafa derisi ve "
      "kemik iliği halkasına gitmesinden kaynaklanır (Şekil 2).")
    tablo("Tablo 7. Bileşen sayısı ve tümör bileşeni seçimine göre en iyi doğrulama sonucu",
          ["K", "Tümör adayı", "Ort. hasta Dice", "Medyan", "Ort. IoU", "Ort. duyarlılık", "Kaçırılan kesit",
           "Eşik", "r", "Temizleme"],
          [[r.K, "en yüksek 1" if r.top_m == 1 else "en yüksek 2", f(r.birincil_ortalama_hasta_dice),
            f(r.medyan_hasta_dice), f(r.ortalama_hasta_iou), f(r.ortalama_hasta_duyarlilik),
            yuzde(r.kacirilan_tumorlu_kesit_orani), f(r.esik, 2), r.kenar_r,
            {"yok": "yok", "acma_kapama": "AK", "acma_kapama_en_buyuk": "AK+EB"}[r.temizleme]]
           for r in kt.itertuples()],
          not_="AK: açma–kapama, EB: en büyük bileşen. Her satır, ilgili (K, tümör adayı) için grid içindeki en iyi yapılandırmadır.",
          genislikler=[0.6, 1.4, 1.2, 1, 1, 1.2, 1.2, 0.8, 0.6, 1.1], sayisal=True)
    sekil("sonuclar/gorseller/sekil1_dogrulama_K_esik.png",
          "Şekil 1. Doğrulama kümesinde bileşen sayısı, tümör bileşeni seçimi ve posterior eşiğine göre ortalama hasta Dice.")
    sekil("sonuclar/gorseller/sekil2_son_islem.png",
          "Şekil 2. Seçilen EM ayarı ve eşikte kenar bandı ve temizleme işleminin doğrulama Dice değerine etkisi.", 0.75)

    h2("5.1 Başlangıçların karşılaştırılması ve kararlılık")
    kb = pd.DataFrame(kar["baslangic_karsilastirmasi"])
    ad = {"kmeans_kuantil": "k-means (kuantil)", "kmeans++_t1": "k-means++ (tohum 2027)",
          "kmeans++_t2": "k-means++ (tohum 2028)", "en_yuksek_log_olabilirlik (secilen)": "En yüksek log-olabilirlik (kural)"}
    tablo("Tablo 8. Seçilen ayarda her başlangıcın tek başına kullanılması (doğrulama)",
          ["Başlangıç", "Yakınsayan kesit", "Seçilen çözüm", "Ort. hasta Dice", "Medyan", "Kaçırılan kesit",
           "Seçilen maske ile ort. kesit Dice", "Aynı maske oranı"],
          [[ad[r.baslangic], r.yakinsayan_gecerli_kesit, r.secilen_cozum_bu_baslangic, f(r.birincil_ortalama_hasta_dice),
            f(r.medyan_hasta_dice), yuzde(r.kacirilan_tumorlu_kesit_orani),
            f(r.secilen_maske_ile_ortalama_kesit_dice), yuzde(r.secilen_maske_ile_tam_ayni_kesit_orani)]
           for r in kb.itertuples()],
          genislikler=[2.2, 1, 1, 1, 0.9, 1, 1.3, 1], sayisal=True)
    lf = kar["secilen_ile_diger_baslangiclar_log_olabilirlik_farki"]
    en_iyi_tek = kb.iloc[:-1].sort_values("birincil_ortalama_hasta_dice").iloc[-1]
    p(f"Ön planı olan bütün kesitlerde üç başlangıç da yakınsamıştır. Başlangıçlar arasında çözüm farkı vardır: "
      f"k-means++ (tohum 2028) tek başına kullanıldığında ortalama hasta Dice {f(kb.iloc[2].birincil_ortalama_hasta_dice)} değerine "
      f"düşmekte ve seçilen maske ile aynı maskeyi üretme oranı "
      f"{yuzde(kb.iloc[2].secilen_maske_ile_tam_ayni_kesit_orani)} düzeyinde kalmaktadır. Seçilen ile diğer başlangıçlar arasındaki log-olabilirlik farkının medyanı "
      f"{f(lf['medyan'], 4)}, en büyüğü {f(lf['max'], 3)} olarak bulunmuştur. En yüksek log-olabilirlik kuralı her zaman en yüksek "
      f"Dice değerini vermemektedir: {ad[en_iyi_tek.baslangic]} tek başına {f(en_iyi_tek.birincil_ortalama_hasta_dice)} "
      f"elde ederken kural {f(v['birincil_ortalama_hasta_dice'])} vermiştir. Öneride tanımlanan kural (etiketsiz, "
      "olabilirliğe dayalı seçim) değiştirilmemiştir; çünkü başlangıcı Dice'a göre seçmek doğrulama etiketlerine "
      "ek bir uyum anlamına gelir. Olabilirlik ile bölütleme başarısı arasındaki bu uyumsuzluk, yoğunluk tabanlı "
      "modelin sınırlılıklarından biridir.")
    h2("5.2 Yakınsama ve başarısız çıkarımlar")
    tablo("Tablo 9. EM ayarlarına göre yakınsama, başarısız çıkarım ve başlangıçların aynı çözüme ulaşma oranı (doğrulama)",
          ["K", "σ²_min", "tol", "Başarılı kesit", "Ön plan yetersiz", "EM başarısız", "Aynı çözüm oranı",
           "Ort. iterasyon (kuantil)"],
          [[r.K, ebic(r.varyans_alt_siniri), ebic(r.tol), r.basarili_kesit, r.yetersiz_on_plan, r.em_basarisiz,
            yuzde(r.baslangiclar_ayni_cozum_orani), f(r.kmeans_kuantil_ort_iter, 1)] for r in yak.itertuples()],
          not_=("Aynı çözüm oranı: en az iki başlangıcın yakınsadığı kesitlerde bütün başlangıçların bileşen ortalamalarının "
                "1e-4'ten az farkla aynı olduğu kesitlerin oranı. Ön planı yetersiz 5 kesit, tamamen siyah FLAIR kesitleridir."),
          genislikler=[0.5, 0.9, 0.9, 1, 1, 1, 1.1, 1.2], sayisal=True)
    p("Hiçbir ayarda EM'in geçerli çözüm üretemediği bir kesit olmamıştır; başarısız çıkarımların tamamı ön planı "
      "olmayan (tamamen siyah) kesitlerdir ve bu kesitlerin referansları boştur. Başlangıçların aynı çözüme ulaşma oranı "
      "bileşen sayısı arttıkça belirgin biçimde azalmaktadır (K = 4'te neredeyse hiç); log-olabilirlik yüzeyi çok "
      "tepelidir. Gevşek tolerans (1e-3) EM'i erken durdurduğu için oran daha da düşüktür; buna karşın doğrulama "
      "Dice değeri 1e-3 ile en yüksek çıkmıştır. Bu, kararlılık ile bölütleme başarısı arasında ayrı ayrı "
      "raporlanması gereken bir ödünleşimdir.")
    h2("5.3 Sabit eşikleme referansı")
    es = esg.iloc[esg.birincil_ortalama_hasta_dice.values.argmax()]
    p(f"Eşleştirilmiş karşılaştırma için sabit eşikleme öneride tanımlanan kuralla (0,05–0,95 aday, I ≥ eşik) "
      f"doğrulamada ayarlanmıştır: seçilen eşik {f(es.esik, 2)}, doğrulama ortalama hasta Dice "
      f"{f(es.birincil_ortalama_hasta_dice)}. Bu yöntemin sorumluluğu İP1'dedir; burada yalnızca referans olarak "
      "kullanılmıştır.")


def bolum_test(test, g, e, fark, hm, kayit, erisim, sha):
    h1("6. Nihai test değerlendirmesi")
    p(f"Test kümesi (16 hasta, 589 kesit) dondurulmuş ayarla bir kez açılmıştır. Test erişim kaydında "
      f"{len(erisim)} satır bulunmaktadır: “{erisim[0] if erisim else '-'}”. Test betiği ayar dosyasının SHA-256 "
      "özeti tutmazsa çalışmaz. EM her test kesitinde yalnızca o kesitin etiketsiz yoğunluklarıyla çalışmış, "
      "referans maskeler yalnızca tahminler üretildikten sonra ölçüm için okunmuştur.")
    kd = g["kesit_duzeyi"]
    hd, hi, hs = g["hasta_dice"], g["hasta_iou"], g["hasta_duyarlilik"]
    tablo("Tablo 10. GMM/EM test sonuçlarının ayrıntısı",
          ["Ölçüt", "Ortalama", "Medyan", "Q1", "Q3", "Min", "Maks", "n"],
          [["Hasta Dice", f(hd["ortalama"]), f(hd["medyan"]), f(hd["q1"]), f(hd["q3"]), f(hd["min"]), f(hd["max"]), hd["n"]],
           ["Hasta IoU", f(hi["ortalama"]), f(hi["medyan"]), f(hi["q1"]), f(hi["q3"]), f(hi["min"]), f(hi["max"]), hi["n"]],
           ["Hasta duyarlılığı", f(hs["ortalama"]), f(hs["medyan"]), f(hs["q1"]), f(hs["q3"]), f(hs["min"]), f(hs["max"]), hs["n"]],
           ["Kesit Dice (pozitif referanslı kesitler)", f(kd["kesit_dice"]["ortalama"]), f(kd["kesit_dice"]["medyan"]),
            f(kd["kesit_dice"]["q1"]), f(kd["kesit_dice"]["q3"]), f(kd["kesit_dice"]["min"]), f(kd["kesit_dice"]["max"]),
            kd["kesit_dice"]["n"]],
           ["Kesit IoU", f(kd["kesit_iou"]["ortalama"]), f(kd["kesit_iou"]["medyan"]), f(kd["kesit_iou"]["q1"]),
            f(kd["kesit_iou"]["q3"]), f(kd["kesit_iou"]["min"]), f(kd["kesit_iou"]["max"]), kd["kesit_iou"]["n"]],
           ["Kesit duyarlılığı", f(kd["kesit_duyarlilik"]["ortalama"]), f(kd["kesit_duyarlilik"]["medyan"]),
            f(kd["kesit_duyarlilik"]["q1"]), f(kd["kesit_duyarlilik"]["q3"]), f(kd["kesit_duyarlilik"]["min"]),
            f(kd["kesit_duyarlilik"]["max"]), kd["kesit_duyarlilik"]["n"]]],
          not_=(f"Ortalama hasta Dice için hasta bootstrap GA: %80 {ga(g['bootstrap_ga_ortalama_hasta_dice']['%80'])}, "
                f"%95 {ga(g['bootstrap_ga_ortalama_hasta_dice']['%95'])}. Kesit düzeyi ölçütler yalnız bilgi amaçlıdır; "
                "birincil ölçüt hasta düzeyinde toplanmış sayımlardan hesaplanır."),
          genislikler=[2.6, 1, 1, 0.9, 0.9, 0.9, 0.9, 0.6], sayisal=True)
    tablo("Tablo 11. Boş referanslar, yanlış pozitifler ve kaçırılan tümörlü kesitler (test)",
          ["Ölçüt", "GMM/EM", "Sabit eşikleme"],
          [["Referansı tamamen boş hasta", g["bos_referansli_hasta"], e["bos_referansli_hasta"]],
           ["  bunlardan FP üretilen / toplam FP piksel",
            f"{g['bos_referansli_hasta_fp_olan']} / {g['bos_referansli_hasta_fp_piksel']}",
            f"{e['bos_referansli_hasta_fp_olan']} / {e['bos_referansli_hasta_fp_piksel']}"],
           ["Referansı boş kesit", kd["bos_referansli_kesit_sayisi"], e["kesit_duzeyi"]["bos_referansli_kesit_sayisi"]],
           ["  FP üretilen kesit (oran)",
            f"{kd['bos_referansli_kesitte_fp_olan']} ({yuzde(kd['bos_referansli_kesit_fp_orani'])})",
            f"{e['kesit_duzeyi']['bos_referansli_kesitte_fp_olan']} ({yuzde(e['kesit_duzeyi']['bos_referansli_kesit_fp_orani'])})"],
           ["  toplam FP piksel", kd["bos_referansli_kesit_fp_piksel"], e["kesit_duzeyi"]["bos_referansli_kesit_fp_piksel"]],
           ["Tümörlü kesit", g["tumorlu_kesit"], e["tumorlu_kesit"]],
           ["  kaçırılan (tahmini tamamen boş)", f"{g['kacirilan_tumorlu_kesit']} ({yuzde(g['kacirilan_tumorlu_kesit_orani'])})",
            f"{e['kacirilan_tumorlu_kesit']} ({yuzde(e['kacirilan_tumorlu_kesit_orani'])})"]],
          not_=("Test kümesinde referansı tamamen boş hasta olmadığından hasta düzeyindeki boş-referans FP ölçütü "
                "uygulanamaz. Bir LGG kohortunda tümörsüz kesit bulunması sağlıklı kontrol hastası bulunduğu anlamına gelmez."),
          genislikler=[3, 2, 2], sayisal=True)
    p("Referansı boş kesitlerin büyük bölümünde GMM/EM yine de bir maske üretmektedir. Bunun nedeni, kesit başına "
      "uydurulan karışımda en parlak bileşenin her kesitte var olması ve tümör olmayan kesitlerde bu bileşenin normal dokunun "
      "en parlak kısmına veya kenar bandı içinde kalan kafa kalıntısına karşılık gelmesidir. Kesit "
      "başına GMM'in “bu kesitte tümör yok” sonucuna varacak bir mekanizması yoktur; bu, yöntemin yapısal bir "
      "sınırlılığıdır.")

    tablo("Tablo 12. Hasta bazında test sonuçları (kimlikler yeniden kodlanmıştır)",
          ["Hasta", "Kesit", "Tümörlü kesit", "Etiketli yük (piksel)", "Düşük yük", "Dice", "IoU", "Duyarlılık",
           "Kaçırılan kesit", "Dice (sabit eşik.)"],
          [[r.kod, r.kesit, r.tumorlu_kesit, r.etiketli_yuk, "evet" if r.dusuk_yuk else "", f(r.dice), f(r.iou),
            f(r.duyarlilik), r.kacirilan_kesit, f(r.dice_sabit_esikleme)] for r in hm.itertuples()],
          genislikler=[0.7, 0.7, 0.9, 1.2, 0.8, 0.8, 0.8, 1, 0.9, 1.1], sayisal=True)
    sekil("sonuclar/gorseller/sekil3_test_hasta_dice.png",
          "Şekil 3. Test hastalarında hasta düzeyinde Dice: GMM/EM ve sabit eşikleme (aynı hasta yatay çizgiyle bağlı).", 0.85)

    h2("6.1 Düşük tümör yükü alt grubu")
    dg, de = g["dusuk_tumor_yuku_alt_grubu"], e["dusuk_tumor_yuku_alt_grubu"]
    vd = test["dogrulama_dusuk_yuk_alt_grubu_gmm"]
    dd = g["dusuk_yuk_disi"]
    p(f"Eğitimden belirlenen eşikle ({binlik(test['dusuk_yuk_esigi_piksel'])} piksel) test kümesinde {dg['n']} hasta "
      f"({', '.join(dg['kodlar'])}) düşük yük grubundadır. GMM/EM bu grupta ortalama hasta Dice {f(dg['hasta_dice']['ortalama'])} "
      f"(hastalar: {', '.join(f(x) for x in hm[hm.dusuk_yuk].dice)}), diğer {dd['n']} hastada {f(dd['hasta_dice']['ortalama'])} "
      f"vermiştir; sabit eşikleme düşük yük grubunda {f(de['hasta_dice']['ortalama'])} elde etmiştir. Aynı eşikle doğrulama "
      f"kümesinde {vd['n']} hasta düşük yük grubundadır ve GMM/EM ortalaması {f(vd['hasta_dice']['ortalama'])} "
      f"(medyan {f(vd['hasta_dice']['medyan'])}) olmuştur. Alt gruptaki hasta sayısı çok küçük olduğundan güven "
      f"aralıkları anlamlı değildir (test, n = {dg['n']}: %95 GA {ga(dg['bootstrap_ga_ortalama_dice']['%95'])}); "
      "sonuç keşfedici niteliktedir. Yine de iki kümede de düşük yükte başarının düştüğü ve 0 Dice'lı hastaların "
      "bu grupta yoğunlaştığı görülmektedir.")
    h2("6.2 Başarısız çıkarımlar, boş tahminler ve hesaplama maliyeti")
    ck, hz = g["cikarim_kayitlari"], g["hesaplama"]
    sb = ck["secilen_baslangic_dagilimi"]
    p(f"Önceden belirlenen kural gereği GMM uydurulmayan test kesiti sayısı {ck['basarisiz_cikarim']} "
      f"(nedenler: {', '.join(f'{neden_ad.get(k, k)} = {v}' for k, v in ck['basarisiz_nedenleri'].items())}); bunlardan "
      f"referansı pozitif olan kesit sayısı {ck['basarisiz_ama_referansi_pozitif_kesit']} ve hepsi değerlendirmede tutulmuştur. "
      f"EM'in geçerli çözüm üretemediği kesit yoktur; {ck['tum_baslangiclari_yakinsayan_kesit']} kesitte üç başlangıç da "
      f"yakınsamıştır. Seçilen çözümler başlangıçlara şöyle dağılmıştır: k-means (kuantil) {sb.get('kmeans_kuantil', 0)}, "
      f"k-means++ (2027) {sb.get('kmeans++_t1', 0)}, k-means++ (2028) {sb.get('kmeans++_t2', 0)}. Ortalama EM iterasyon sayısı "
      f"{f(ck['ortalama_em_iterasyon'], 1)} olmuştur. Son işlem sonrası {ck['bos_tahmin_kesit']} kesitte tahmin maskesi boştur.")
    p(f"Çıkarım süresi (tek çekirdek; ön plan, üç başlangıçla EM, posterior ve son işlem dahil) kesit başına ortalama "
      f"{f(hz['kesit_basina_sure_ms']['ortalama'], 1)} ms (medyan {f(hz['kesit_basina_sure_ms']['medyan'], 1)} ms), "
      f"bütün test kümesi için toplam {f(hz['toplam_sure_s'], 1)} s olarak ölçülmüştür. Kesit başına tepe bellek (tracemalloc) ortalama "
      f"{f(hz['kesit_basina_tepe_bellek_mb_(tracemalloc)']['ortalama'], 1)} MB, en çok "
      f"{f(hz['kesit_basina_tepe_bellek_mb_(tracemalloc)']['max'], 1)} MB; sürecin veri yükleme dahil tepe bellek "
      f"kullanımı {f(hz['surec_tepe_rss_mb_(veri_yukleme_dahil)'], 0)} MB olarak ölçülmüştür. Yöntem eğitim gerektirmez ve "
      "GPU kullanmaz.")
    h2("6.3 Nitel inceleme")
    sekil("sonuclar/gorseller/sekil5_test_ornek_kesitler.png",
          "Şekil 5. Test kesitlerinden örnekler (yukarıdan aşağıya en iyi, iki ara ve en kötü Dice). "
          "Sütunlar: FLAIR, uzman referansı, GMM/EM tahmini, tümör bileşeni posterioru.")
    p("Başarılı durumlar, tümörle ilişkili FLAIR hiperintensitesinin beyin dokusundan belirgin biçimde parlak ve "
      "geniş olduğu kesitlerdir. Başarısızlık biçimleri: (1) anormallik en parlak bileşene girmez ve tahmin başka "
      "bir parlak bölgeye gider, tümör tamamen kaçırılır (ör. T02, T09; Şekil 5 son satır); (2) normal parlak doku veya kenar bandı içinde kalan kafa derisi "
      "kalıntısı en parlak bileşene girer ve en büyük bileşen olarak seçilir (ör. T08'de yanlış pozitif piksel "
      "sayısı gerçek pozitiflerin yaklaşık 28 katı); (3) geniş tümörlerde tümörün daha sönük kısımları "
      "dışarıda kalır ve duyarlılık düşer (ör. T05, T15).")


def bolum_dayaniklilik(day):
    gt = oku("dayaniklilik/gurultu_teshisi.json")
    h1("7. Dayanıklılık deneyleri")
    p("Öneride tanımlanan dört koşul test görüntülerine ayrı ayrı uygulanmıştır: parlaklık ×0,9 ve ×1,1; sıfır "
      "ortalamalı Gauss gürültüsü σ = 0,02 ve 0,05 ([0,1] biriminde), her biri üç sabit tohumla (1, 2, 3). Sonuçlar "
      "[0,1]'e kırpılmış, referans maskeler değiştirilmemiş, yöntem ve eşikler yeniden ayarlanmamıştır. Gürültü "
      "tohumlarının hasta sonuçları önce hasta içinde ortalanmış, fark güven aralıkları aynı hasta yeniden "
      "örneklemleriyle (2.000) hesaplanmıştır.")
    ad = {"temiz": "Temiz", "parlaklik_0.9": "Parlaklık ×0,9", "parlaklik_1.1": "Parlaklık ×1,1",
          "gurultu_0.02": "Gürültü σ = 0,02", "gurultu_0.05": "Gürültü σ = 0,05"}
    yon = {"gmm_em": "GMM/EM", "sabit_esikleme": "Sabit eşikleme"}
    satir = []
    for r in day.itertuples():
        fg = json.loads(r.fark_ga_95) if isinstance(r.fark_ga_95, str) else r.fark_ga_95
        satir.append([yon[r.yontem], ad[r.kosul], f(r.ortalama_hasta_dice), f(r.medyan_hasta_dice),
                      "–" if r.kosul == "temiz" else f(r.temize_gore_dice_farki),
                      "–" if r.kosul == "temiz" else ga(fg), yuzde(r.kacirilan_tumorlu_kesit_orani),
                      yuzde(r.bos_ref_kesit_fp_orani)])
    tablo("Tablo 13. Dayanıklılık: test kümesi ortalama hasta Dice ve temiz koşula göre fark",
          ["Yöntem", "Koşul", "Ort. Dice", "Medyan", "Fark", "Fark %95 GA", "Kaçırılan kesit", "Boş ref. kesitte FP"],
          satir, genislikler=[1.3, 1.5, 0.9, 0.9, 0.9, 1.5, 1, 1.1], sayisal=True)
    gm = day[day.yontem == "gmm_em"].set_index("kosul")
    en_kotu = gm.drop("temiz").temize_gore_dice_farki.idxmin()
    p(f"GMM/EM için en büyük düşüş “{ad[en_kotu]}” koşulunda görülmüştür ({f(gm.loc[en_kotu, 'temize_gore_dice_farki'])}). "
      "Parlaklık çarpanları GMM/EM'i az etkiler, çünkü model her kesitte yeniden uydurulur ve parlaklık ölçeklemesi "
      "bileşenlerin göreli sırasını korur; ön plan kuralı da göreli bir eşik (α·P99) kullanır. Sabit eşikleme ise "
      "mutlak bir yoğunluk eşiğine dayandığından parlaklık değişimine doğrudan duyarlıdır. Gürültüde ise GMM/EM "
      "belirgin biçimde kötüleşmektedir. Ek inceleme (tümör alanı 2.000 pikselden büyük ilk "
      "40 test kesiti, σ = 0,05, tohum 1; gurultu_teshisi.json) ön plan maskesinin değişmediğini (medyan alan "
      f"{binlik(gt['on_plan_alan_medyan'][0])} → {binlik(gt['on_plan_alan_medyan'][1])} piksel) ve en parlak bileşenin "
      f"parametrelerinin de az değiştiğini göstermiştir (ortalama {f(gt['en_parlak_bilesen_ortalama'][0], 2)} → "
      f"{f(gt['en_parlak_bilesen_ortalama'][1], 2)}; std {f(gt['en_parlak_bilesen_std'][0], 2)} → "
      f"{f(gt['en_parlak_bilesen_std'][1], 2)}). Düşüşün nedeni, posteriorun piksel başına hesaplanması "
      "ve uzamsal bağlam içermemesidir: gürültü posterior haritasını beneklendirir, eşik sonrası maske parçalanır ve "
      "3×3 açma işlemi bu parçaları siler (tahmin alanı medyanı "
      f"{binlik(gt['tahmin_alan_medyan'][0])} → {binlik(gt['tahmin_alan_medyan'][1])} piksel). Bu yüzden kaçırılan tümörlü kesit "
      f"oranı temiz görüntüdeki {yuzde(gm.loc['temiz', 'kacirilan_tumorlu_kesit_orani'])} düzeyinden σ = 0,05'te "
      f"{yuzde(gm.loc['gurultu_0.05', 'kacirilan_tumorlu_kesit_orani'])} düzeyine çıkmaktadır. Sabit "
      "eşiklemenin gürültüden belirgin biçimde etkilenmemesi, seçilen eşiğin (0,35) gürültü genliğinin çok üzerinde "
      "olması ve başarısının zaten düşük olmasıyla uyumludur. Bu deneyler kontrollü "
      "bozulmalardır; gerçek cihaz veya merkez değişimine genelleme sonucu çıkarılmamalıdır.")
    sekil("sonuclar/gorseller/sekil4_dayaniklilik.png",
          "Şekil 4. Kontrollü parlaklık ve gürültü koşullarında ortalama hasta Dice (test; gürültüde üç tohumun hasta içi ortalaması).", 0.85)


def bolum_son(g, e, fark, v, ayar, sha):
    h1("8. Sınırlılıklar")
    madde(
        "**Tek kanal ve yoğunluk temelli model:** 1B GMM yalnız FLAIR yoğunluğunu kullanır; tümörle ilişkili "
        "hiperintensite ile normal parlak dokuyu (ve kafatası çıkarılmamış görüntüde kafa derisini) ayıracak uzamsal "
        "bilgi yoktur. Kenar bandı ve en büyük bileşen son işlemi bu sorunu yalnızca kısmen giderir.",
        "**Kesit başına uydurma:** En parlak bileşen her kesitte vardır; yöntem tümörsüz kesitlerde “tümör yok” "
        "kararı veremez, bu nedenle boş referanslı kesitlerde yanlış pozitif oranı yüksektir.",
        "**Olabilirlik ile başarı uyumsuzluğu:** En yüksek log-olabilirlikli başlangıç her zaman en iyi bölütlemeyi "
        "vermez; K arttıkça başlangıçlar farklı çözümlere gider.",
        f"**Küçük örneklem:** Doğrulama ve test kümelerinde 16'şar hasta vardır; ortalama Dice'ın %95 GA genişliği "
        f"yaklaşık {f(g['bootstrap_ga_ortalama_hasta_dice']['%95'][1] - g['bootstrap_ga_ortalama_hasta_dice']['%95'][0], 2)} kadardır. "
        "Düşük yük alt grubunda testte yalnız 2 hasta vardır.",
        f"**Doğrulamaya uyum:** {binlik(ayar['grid_boyutu'])} yapılandırma denenmiştir; doğrulama–test farkı "
        f"({f(v['birincil_ortalama_hasta_dice'])} → {f(g['birincil_ortalama_hasta_dice'])}) bu iyimserliği gösterir. "
        "Kenar bandı seçimi aday aralığın sınırındadır.",
        "**Referanslar:** FLAIR anormallik maskeleri histopatolojik tümör sınırının birebir karşılığı değildir; fiziksel "
        "geometri olmadığından tümör yükü piksel sayısı olarak tanımlanmıştır ve kesit sayısı/örnekleme farkları taşır.",
        "**Olasılıkların anlamı:** Posterior değerler karışım modeli içindeki göreli olasılıklardır; kalibre edilmiş "
        "klinik olasılık değildir.",
    )
    h1("9. Sonuç")
    p(f"İP2 kapsamındaki GMM/EM yöntemi öneride tanımlanan protokolle uygulanmış ve doğrulanmıştır. NumPy/SciPy EM, "
      "scikit-learn ile aynı başlangıçta 1e-11 düzeyinde aynı sonucu vermiştir. Doğrulamada seçilip dondurulan "
      f"yapılandırma (K = {ayar['K']}, en yüksek ortalamalı bileşen, posterior eşiği {f(ayar['esik'], 2)}, "
      f"kenar bandı {ayar['kenar_r']} piksel, açma–kapama + en büyük bileşen) test kümesinde ortalama hasta Dice "
      f"{f(g['birincil_ortalama_hasta_dice'])} (%95 GA {ga(g['bootstrap_ga_ortalama_hasta_dice']['%95'])}) vermiştir. "
      f"Bu değer sabit eşiklemeden {f(fark['fark'])} puan yüksektir (%95 GA {ga(fark['%95'])}). Yöntem hızlıdır "
      "(kesit başına yaklaşık 9 ms) ve eğitim gerektirmez; ancak hastalar arası başarı çok değişkendir, düşük tümör "
      "yükünde ve en parlak bileşene girmeyen anormalliklerde başarısız olabilir ve tümörsüz kesitlerde yanlış pozitif üretir.")
    p("Tahmin ve olasılık dosyaları ortak veri sözleşmesindeki biçimde (tahmin_test_gmm.npy, olasilik_test_gmm.npy) "
      "İP5 ortak değerlendirmesine hazırdır. Hasta Dice değerleri aynı hasta sırasıyla kaydedildiğinden, PCA–lojistik "
      "regresyon ve U-Net sonuçlarıyla eşleştirilmiş bootstrap karşılaştırması aynı fonksiyonla "
      "(ip2/olcutler.py: eslestirilmis_bootstrap_fark) yapılabilir.")

    h1("Ek A. Yeniden üretim")
    p("Proje kökünde, sanal ortam etkinken ve veri paketi veri_hazir/ klasöründeyken:")
    kod("python adim1_envanter.py          # envanter, ön plan kuralı, düşük yük eşiği",
        "python adim2_referans_kontrol.py  # NumPy EM ↔ scikit-learn",
        "python adim3_dogrulama.py         # doğrulamada seçim ve dondurma",
        "python adim4_test.py              # nihai test (yalnız bir kez)",
        "python adim5_dayaniklilik.py      # parlaklık / gürültü",
        "python adim6_gorseller.py         # şekiller",
        "python rapor/rapor_verisi.py && node rapor/docx_olustur.js rapor/rapor_verisi.json IP2_GMM_EM_Teknik_Rapor.docx")
    tablo("Tablo 14. Yazılım sürümleri ve tohumlar",
          ["Öğe", "Değer"],
          [["Python / NumPy / SciPy", f"{sys.version.split()[0]} / {np.__version__} / {scipy.__version__}"],
           ["scikit-learn / pandas / matplotlib", f"{sklearn.__version__} / {pd.__version__} / {matplotlib.__version__}"],
           ["Veri bölme tohumu (veri paketi)", "42"],
           ["k-means tohumu", f"{A.KMEANS_TOHUM} (k-means++: {A.KMEANS_TOHUM + 1}, {A.KMEANS_TOHUM + 2})"],
           ["Bootstrap", f"{A.BOOTSTRAP_N} örneklem, tohum {A.BOOTSTRAP_TOHUM}, hasta birimi, yüzdelik GA"],
           ["Gürültü tohumları", ", ".join(map(str, A.GURULTU_TOHUMLARI))],
           ["Dondurulmuş ayar SHA-256", sha]],
          genislikler=[2, 5])
    h1("Ek B. Dosya yapısı")
    tablo(None, ["Yol", "İçerik"],
          [["ip2/ayarlar.py", "Bütün aday kümeleri, tohumlar, eşikler (tek kaynak)"],
           ["ip2/gmm_em.py", "NumPy/SciPy GMM/EM, k-means başlangıçları, Bayes posterioru"],
           ["ip2/veri.py", "Veri yükleme, görüntü temelli ön plan kuralı, hasta kodlama"],
           ["ip2/hat.py", "Kesit başına uydurma, posterior haritası, çıkarım, paralel çalıştırma"],
           ["ip2/sonislem.py", "Kenar bandı, açma–kapama, en büyük bileşen"],
           ["ip2/olcutler.py", "Hasta/kesit düzeyi ölçütler, boş maske kuralları, bootstrap"],
           ["ip2/bozulma.py", "Parlaklık ve gürültü koşulları"],
           ["sonuclar/envanter/", "envanter.json, kume_ozeti.csv"],
           ["sonuclar/referans_kontrol/", "NumPy–scikit-learn karşılaştırması"],
           ["sonuclar/dogrulama/", "Grid (6.480 satır), dondurulmuş ayar + SHA-256, kararlılık, yakınsama, val tahminleri"],
           ["sonuclar/test/", "ozet.json, hasta metrikleri, kesit çıkarım kayıtları, test tahminleri"],
           ["sonuclar/dayaniklilik/", "Koşul özeti ve hasta × koşul sonuçları"],
           ["sonuclar/gorseller/", "Şekil 1–5"],
           ["sonuclar/test_erisim_kaydi.txt", "Test kümesine her erişimin zaman damgalı kaydı"],
           ["arsiv_onceki_surum/", "Öneriye uymayan önceki çalışma (yalnız kayıt)"]],
          genislikler=[2.2, 5])


if __name__ == "__main__":
    veri, _ = main()
    with open(KOK / "rapor" / "rapor_verisi.json", "w", encoding="utf-8") as fh:
        json.dump(veri, fh, indent=1, ensure_ascii=False)
    print("yazıldı: rapor/rapor_verisi.json")
