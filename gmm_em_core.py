import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


class NumericalGMM1D:
    def __init__(
        self,
        n_components: int = 3,
        tol: float = 1e-3,
        max_iter: int = 60,
        reg_covar: float = 1e-5,
        n_init: int = 2,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.tol = tol
        self.max_iter = max_iter
        self.reg_covar = reg_covar
        self.n_init = max(2, n_init)
        self.random_state = random_state

        self.weights_ = None
        self.means_ = None
        self.variances_ = None
        self.converged_ = False
        self.lower_bound_ = -np.inf
        self.n_iter_ = 0

    def _initialize_parameters(self, X: np.ndarray, init_idx: int, rng: np.random.Generator):
        N = X.shape[0]
        K = self.n_components

        if init_idx == 0:
            quantiles = np.linspace(1.0 / (K + 1), K / (K + 1), K)
            init_centers = np.quantile(X, quantiles)
        else:
            q = np.clip(np.linspace(0.15, 0.85, K) + rng.uniform(-0.05, 0.05, size=K), 0.02, 0.98)
            init_centers = np.quantile(X, np.sort(q))

        labels = np.argmin(np.abs(X[:, None] - init_centers[None, :]), axis=1)

        weights = np.zeros(K, dtype=np.float64)
        means = np.zeros(K, dtype=np.float64)
        variances = np.zeros(K, dtype=np.float64)
        global_var = max(float(np.var(X)), self.reg_covar)

        for k in range(K):
            pts = X[labels == k]
            if pts.size > 1:
                weights[k] = pts.size / N
                means[k] = float(np.mean(pts))
                variances[k] = max(float(np.var(pts)), self.reg_covar)
            else:
                weights[k] = 1.0 / N
                means[k] = float(init_centers[k])
                variances[k] = global_var

        weights /= np.sum(weights)
        return weights, means, variances

    def _e_step(self, X: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray):
        log_w = np.log(np.maximum(weights, 1e-15))
        log_prob = -0.5 * (np.log(2.0 * np.pi * variances[None, :]) + ((X[:, None] - means[None, :]) ** 2) / variances[None, :])
        weighted = log_prob + log_w[None, :]
        norm = logsumexp(weighted, axis=1)
        resp = np.exp(weighted - norm[:, None])
        return float(np.mean(norm)), resp

    def _m_step(self, X: np.ndarray, resp: np.ndarray):
        N = X.shape[0]
        nk = np.sum(resp, axis=0) + 1e-12
        weights = nk / N
        weights /= np.sum(weights)
        means = np.sum(resp * X[:, None], axis=0) / nk
        variances = np.maximum(np.sum(resp * ((X[:, None] - means[None, :]) ** 2), axis=0) / nk, self.reg_covar)
        return weights, means, variances

    def _run_single_init(self, X: np.ndarray, init_idx: int, rng: np.random.Generator):
        w, m, v = self._initialize_parameters(X, init_idx, rng)
        prev_ll = -np.inf
        converged = False
        iters = 0

        for it in range(1, self.max_iter + 1):
            iters = it
            ll, resp = self._e_step(X, w, m, v)
            if not np.isfinite(ll):
                return False, -np.inf, None, None, None, iters
            w, m, v = self._m_step(X, resp)
            if np.any(~np.isfinite(m)) or np.any(~np.isfinite(v)) or np.any(v <= 0):
                return False, -np.inf, None, None, None, iters
            if abs(ll - prev_ll) < self.tol:
                converged = True
                prev_ll = ll
                break
            prev_ll = ll

        return converged, prev_ll, w, m, v, iters

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64).ravel()
        if X.size < self.n_components * 5:
            self.converged_ = False
            return self

        rng = np.random.default_rng(self.random_state)
        best_ll = -np.inf
        best_params = None

        for init_idx in range(self.n_init):
            conv, ll, w, m, v, iters = self._run_single_init(X, init_idx, rng)
            if conv and ll > best_ll:
                best_ll = ll
                best_params = (w, m, v, iters)

        if best_params is None:
            self.converged_ = False
            return self

        w, m, v, iters = best_params
        order = np.argsort(m)
        self.weights_ = w[order]
        self.means_ = m[order]
        self.variances_ = v[order]
        self.lower_bound_ = best_ll
        self.n_iter_ = iters
        self.converged_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.converged_:
            raise RuntimeError("Model yakınsamadı.")
        X = np.asarray(X, dtype=np.float64).ravel()
        _, resp = self._e_step(X, self.weights_, self.means_, self.variances_)
        return resp


def verify_against_sklearn(X: np.ndarray, n_components: int = 3, reg_covar: float = 1e-5, tol: float = 1e-5):
    X = np.asarray(X, dtype=np.float64).ravel()
    helper = NumericalGMM1D(n_components=n_components, tol=tol, max_iter=200, reg_covar=reg_covar, n_init=1, random_state=42)
    rng = np.random.default_rng(42)
    w0, m0, v0 = helper._initialize_parameters(X, 0, rng)

    prev_ll = -np.inf
    w, m, v = w0.copy(), m0.copy(), v0.copy()
    for _ in range(200):
        ll, resp = helper._e_step(X, w, m, v)
        w, m, v = helper._m_step(X, resp)
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    order = np.argsort(m)
    w, m, v = w[order], m[order], v[order]

    sk_gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        tol=tol,
        reg_covar=reg_covar,
        max_iter=200,
        weights_init=w0,
        means_init=m0.reshape(-1, 1),
        precisions_init=(1.0 / v0).reshape(-1, 1, 1),
    )
    sk_gmm.fit(X.reshape(-1, 1))
    sk_order = np.argsort(sk_gmm.means_.ravel())

    mean_diff = float(np.max(np.abs(m - sk_gmm.means_.ravel()[sk_order])))
    var_diff = float(np.max(np.abs(v - sk_gmm.covariances_.ravel()[sk_order])))
    weight_diff = float(np.max(np.abs(w - sk_gmm.weights_[sk_order])))

    return {
        "max_mean_diff": mean_diff,
        "max_var_diff": var_diff,
        "max_weight_diff": weight_diff,
        "is_numerically_equivalent": bool(mean_diff < 1e-3 and var_diff < 1e-3),
    }
