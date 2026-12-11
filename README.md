# GMM ile Beyin MR Tümör Segmentasyonu (TÜBİTAK İP2)

TCGA-LGG FLAIR kesitlerinde GMM tabanlı tümör segmentasyonu.
Nihai test sonucu: Dice 0.558 (medyan 0.583, IoU 0.447).
Ayrıntılı analiz: GMM_Tumor_Segmentasyonu_Rapor.docx

## Kurulum
    pip install -r requirements.txt

## Veri
Veri bu depoda YOKTUR. `veri_hazir/` klasörünü proje köküne koyun
(X_*.npy, y_*.npy, ids_*.csv ve veri_yukle.py içermeli).
Komutları proje kökünden çalıştırın.

## Çalıştırma
    cp best_v2_refine_0558.json best_v2_refine.json
    python gmm_v2.py test2        # nihai model, test kümesi (Dice ~0.5578 beklenir)
    python run_val_ip2.py         # baseline (1D GMM), val kümesi
    python gmm_v2.py diagnose     # teşhis görselleri
