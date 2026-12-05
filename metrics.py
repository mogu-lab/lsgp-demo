"""Read-outs used in the paper's synthetic experiments."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

# Per-row log-likelihoods are floored at log(machine epsilon), as scikit-learn's log_loss does.
LL_FLOOR = float(np.log(np.finfo(np.float64).eps))


def log_likelihood(row_ll):
    """Mean per-row predictive log-likelihood (each row floored at ``LL_FLOOR``)."""
    return float(np.mean(np.maximum(row_ll, LL_FLOOR)))


def per_patient_ap(y, prob, pid):
    """Average precision per patient, for patients with both classes among the rows.

    Returns ``{patient_id: AP}``; patients with a single class are omitted (AP is undefined).
    """
    out = {}
    for p in np.unique(pid):
        m = pid == p
        if len(np.unique(y[m])) == 2:
            out[int(p)] = float(average_precision_score(y[m], prob[m]))
    return out


def mods(A):
    """Mean off-diagonal similarity. ``MODS = 1`` (to two decimals) is personalization collapse."""
    off = ~np.eye(A.shape[0], dtype=bool)
    return float(A[off].mean())


def is_collapsed(A):
    """Personalization collapse: the mean off-diagonal similarity rounds to 1.00."""
    return round(mods(A), 2) == 1.0


def recovery(A, normals, rows=None):
    """Spearman rank correlation between the learned and the true similarity ``v_n^T v_m`` over
    off-diagonal pairs; ``NaN`` when the learned similarity is constant.

    ``rows`` (a boolean mask over patients) restricts to pairs involving at least one of them.
    """
    G = normals @ normals.T
    iu, ju = np.triu_indices(A.shape[0], 1)
    keep = np.ones(len(iu), bool) if rows is None else (rows[iu] | rows[ju])
    a, g = A[iu, ju][keep], G[iu, ju][keep]
    if len(a) < 2 or np.ptp(a) == 0:
        return float("nan")
    return float(spearmanr(a, g).correlation)
