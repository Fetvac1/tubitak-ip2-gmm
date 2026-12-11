"""TÜBİTAK 2209-A - İP2: GMM/EM ile beyin MR (FLAIR) tümör bölütleme."""
import os

# fork tabanlı paralel havuzlarla güvenli çalışmak için BLAS iş parçacıkları tek tutulur
for _d in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_d, "1")
