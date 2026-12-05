import numpy as np
import pandas as pd

class GaussianHMM2State:
    """
    2-state Gaussian HMM for market regime monitoring.
    Built from scratch — no external dependencies.
    USE: Monitoring tool only. Not a production trading signal.
    FIX (Issue #6): predict_proba() uses causal forward-only probabilities.
    """

    def __init__(self, n_iter=200, tol=1e-6, random_state=42):
        self.n_iter       = n_iter
        self.tol          = tol
        self.random_state = random_state
        self.A = self.mu = self.sigma = self.pi = None
        self.converged = False

    def _gaussian_pdf(self, x, mu, sigma):
        return (1/(sigma*np.sqrt(2*np.pi)) *
                np.exp(-0.5*((x-mu)/sigma)**2))

    def _emission_prob(self, x):
        B = np.zeros((len(x), 2))
        for k in range(2):
            B[:, k] = self._gaussian_pdf(x, self.mu[k], self.sigma[k])
        return np.maximum(B, 1e-300)

    def _forward(self, B):
        T = B.shape[0]
        alpha = np.zeros((T, 2))
        scales = np.zeros(T)
        alpha[0] = self.pi * B[0]
        scales[0] = max(alpha[0].sum(), 1e-300)
        alpha[0] /= scales[0]
        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ self.A) * B[t]
            scales[t] = max(alpha[t].sum(), 1e-300)
            alpha[t] /= scales[t]
        return alpha, scales

    def _backward(self, B, scales):
        T = B.shape[0]
        beta = np.zeros((T, 2))
        beta[-1] = 1.0
        for t in range(T-2, -1, -1):
            beta[t] = self.A @ (B[t+1] * beta[t+1])
            beta[t] /= scales[t+1]
            beta[t] = np.maximum(beta[t], 1e-300)
        return beta

    def _e_step(self, x, B):
        alpha, scales = self._forward(B)
        beta = self._backward(B, scales)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        T = len(x)
        xi = np.zeros((T-1, 2, 2))
        for t in range(T-1):
            xi[t] = alpha[t:t+1].T * self.A * B[t+1] * beta[t+1]
            xi[t] /= max(xi[t].sum(), 1e-300)
        return gamma, xi, np.sum(np.log(scales))

    def _m_step(self, x, gamma, xi):
        self.pi = gamma[0]
        self.A = xi.sum(axis=0)
        self.A /= self.A.sum(axis=1, keepdims=True)
        for k in range(2):
            g = gamma[:, k]
            t = g.sum()
            self.mu[k] = (g * x).sum() / t
            self.sigma[k] = max(
                np.sqrt((g * (x-self.mu[k])**2).sum()/t), 1e-4)

    def fit(self, x):
        np.random.seed(self.random_state)
        self.mu    = np.array([np.percentile(x,75), np.percentile(x,25)])
        self.sigma = np.array([x.std()*0.7, x.std()*1.3])
        self.pi    = np.array([0.6, 0.4])
        self.A     = np.array([[0.95,0.05],[0.10,0.90]])
        prev_ll = -np.inf
        for _ in range(self.n_iter):
            B = self._emission_prob(x)
            gamma, xi, ll = self._e_step(x, B)
            self._m_step(x, gamma, xi)
            if abs(ll - prev_ll) < self.tol:
                self.converged = True
                break
            prev_ll = ll
        if self.mu[0] < self.mu[1]:
            self.mu = self.mu[[1,0]]
            self.sigma = self.sigma[[1,0]]
            self.pi = self.pi[[1,0]]
            self.A = self.A[[1,0]][:,[1,0]]
        return self

    def predict_proba_filtered(self, x):
        """Causal — forward pass only. Valid for backtesting."""
        B = self._emission_prob(x)
        alpha, _ = self._forward(B)
        return alpha[:, 0]

    def predict_proba(self, x):
        """Default — calls predict_proba_filtered (causal)."""
        return self.predict_proba_filtered(x)

    def predict_proba_smoothed(self, x):
        """ACADEMIC USE ONLY — uses future observations."""
        B = self._emission_prob(x)
        alpha, scales = self._forward(B)
        beta = self._backward(B, scales)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        return gamma[:, 0]

    def get_params(self):
        return {
            "state_means": self.mu,
            "state_stds": self.sigma,
            "transition_matrix": self.A,
            "initial_probs": self.pi,
            "converged": self.converged
        }


def portfolio_trending_probability(prices, assets, asset_params,
                                    is_end, returns=None):
    """
    Average P(trending) across portfolio assets.
    Monitoring tool only. Alert threshold: < 0.3
    FIX (Issue #6): uses predict_proba_filtered — causal only.
    """
    if returns is None:
        returns = prices.pct_change()
    all_probs = []
    for ticker in assets:
        r_is  = returns[ticker][:is_end].dropna().values
        r_all = returns[ticker].dropna().values
        hmm = GaussianHMM2State()
        hmm.fit(r_is)
        prob = pd.Series(
            hmm.predict_proba_filtered(r_all),
            index=returns[ticker].dropna().index
        )
        all_probs.append(prob)
    return pd.concat(all_probs, axis=1).mean(axis=1)
