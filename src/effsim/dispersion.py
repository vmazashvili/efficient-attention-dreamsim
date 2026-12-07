"""Embedding dispersion (SPEC §8.3): Gaussian and Kozachenko-Leonenko entropy, effective rank, linear CKA."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln
from sklearn.covariance import LedoitWolf


def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def pca(x, dim=64):
    """Projection of centred rows onto the top `dim` principal axes."""
    x = np.asarray(x, dtype=np.float64)
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:dim].T


def ledoit_wolf_cov(z):
    return LedoitWolf().fit(z).covariance_


def gaussian_entropy(cov):
    """Differential entropy in nats of N(mu, cov): 1/2 logdet(2 pi e cov)."""
    cov = np.atleast_2d(cov)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("covariance is not positive definite")
    return 0.5 * (cov.shape[0] * np.log(2 * np.pi * np.e) + logdet)


def kl_entropy(z, k=5):
    """Kozachenko-Leonenko k-NN entropy in nats: psi(n) - psi(k) + log V_d + d * mean(log eps_k)."""
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape
    eps = cKDTree(z).query(z, k=k + 1)[0][:, k]
    if np.any(eps == 0):
        raise ValueError("duplicate points: k-NN distance is zero")
    log_unit_ball = (d / 2) * np.log(np.pi) - gammaln(d / 2 + 1)
    return digamma(n) - digamma(k) + log_unit_ball + d * np.mean(np.log(eps))


def effective_rank(cov):
    """Roy & Vetterli 2007: exp of the Shannon entropy of the normalised eigenvalue spectrum."""
    s = np.clip(np.linalg.eigvalsh(np.atleast_2d(cov)), 0, None)
    p = s[s > 0] / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def linear_cka(x, y):
    """Kornblith et al. 2019, linear kernel, on column-centred (n, d1) and (n, d2) features."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def dispersion(emb, dim=64, k=5):
    """L2-normalise, PCA to `dim`; Gaussian (Ledoit-Wolf) and KL entropy there.

    Effective rank uses the full-dimensional sample covariance of the normalised embeddings, since PCA caps it at dim.
    """
    x = l2_normalize(emb)
    z = pca(x, dim)
    return {"gaussian_entropy": gaussian_entropy(ledoit_wolf_cov(z)), "kl_entropy": kl_entropy(z, k),
            "effective_rank": effective_rank(np.cov(x, rowvar=False)), "n": len(x), "dim": z.shape[1]}
