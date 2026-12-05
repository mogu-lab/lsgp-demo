"""The synthetic "Hemisphere" benchmark and its blocked-temporal split.

Each patient ``n`` has a direction ``v_n`` on the upper unit semicircle; its surveys are pairs
of 0--10 Likert responses ``x_i``, labeled by a patient-specific decision boundary::

    v_n = (z_1, |z_2|) / ||z||,   z ~ N(0, I_2)
    c_i = (x_i - 5) / 5
    y_i ~ Bernoulli(sigmoid(gamma * (c_i^T v_{n_i} - delta)))

``gamma`` sets the boundary sharpness and ``delta >= 0`` shifts each boundary outward: at
``delta = 0`` classes are roughly balanced, while ``delta > 0`` makes events rare (only each
patient's outer region is positive). The ground-truth patient similarity is ``v_n^T v_m``.

``generate_hemisphere`` reproduces the paper's cohorts exactly (same seed, same draws).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_hemisphere(n_patients, rows_per_patient, steepness, offset=0.0, seed=0):
    """Draw one Hemisphere cohort.

    Args:
        n_patients: number of patients ``N``.
        rows_per_patient: surveys per patient.
        steepness: boundary sharpness ``gamma``.
        offset: boundary offset ``delta``; ``0.757`` with ``steepness=12`` gives ~4% prevalence.
        seed: random seed.

    Returns:
        dict with ``X`` (n, 2) Likert responses, ``y`` (n,) labels, ``pid`` (n,) patient ids
        (sorted along the semicircle) and ``normals`` (N, 2) true patient directions.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_patients, 2))
    normals = z / np.linalg.norm(z, axis=1, keepdims=True)
    normals[:, -1] = np.abs(normals[:, -1])
    normals = normals[np.argsort(np.arctan2(normals[:, 1], normals[:, 0]))]

    k = rows_per_patient
    X, Y = [], []
    for i in range(n_patients):
        lik = np.clip(np.round(5.0 + 2.0 * rng.normal(size=(k, 2))), 0, 10).astype(int)
        p = 1.0 / (1.0 + np.exp(-steepness * ((lik - 5.0) / 5.0 @ normals[i] - offset)))
        X.append(lik)
        Y.append((rng.uniform(size=k) < p).astype(int))
    return dict(X=np.concatenate(X).astype(float), y=np.concatenate(Y),
                pid=np.repeat(np.arange(n_patients), k), normals=normals)


def positive_blocks(y):
    """Maximal runs of consecutive positives, as half-open ``(start, stop)`` row positions."""
    blocks, start = [], None
    for row, label in enumerate(np.asarray(y).astype(int)):
        if label == 1 and start is None:
            start = row
        elif label != 1 and start is not None:
            blocks.append((start, row))
            start = None
    if start is not None:
        blocks.append((start, len(y)))
    return blocks


def _snap(cut, blocks):
    """Move a cut that falls inside a positive block to the block's nearer edge."""
    for start, stop in blocks:
        if start < cut < stop:
            return start if (cut - start) <= (stop - cut) else stop
    return cut


def temporal_cuts(n_rows, blocks, train_frac):
    """``(train_end, val_end)`` for one patient: train ``[0, train_end)``, validation
    ``[train_end, val_end)``, test ``[val_end, n)``, with validation and test each taking half of
    the remainder. No positive block is split, and every patient keeps a training row."""
    val_frac = (1.0 - train_frac) / 2.0
    train_end = _snap(int(round(train_frac * n_rows)), blocks)
    if train_end <= 0:
        train_end = blocks[0][1] if blocks and blocks[0][0] == 0 else 1
    val_end = _snap(int(round((train_frac + val_frac) * n_rows)), blocks)
    return train_end, min(max(val_end, train_end), n_rows)


def split_and_scale(data, train_frac=0.5):
    """Blocked-temporal train / validation / test split, per patient in survey order, with the
    features min--max scaled to ``[0, 1]`` on the training rows.

    Returns a dict of ``(X, y)`` pairs under ``"train"``, ``"val"`` and ``"test"``, in the format
    the LSGP models take: ``X`` is a DataFrame whose first column is ``ppt_id`` followed by the
    features, and ``y`` is a Series of binary labels.
    """
    X, y, pid = data["X"], data["y"], data["pid"]
    idx = {"train": [], "val": [], "test": []}
    for p in np.unique(pid):
        rows = np.flatnonzero(pid == p)
        tr_end, va_end = temporal_cuts(len(rows), positive_blocks(y[rows]), train_frac)
        idx["train"].extend(rows[:tr_end])
        idx["val"].extend(rows[tr_end:va_end])
        idx["test"].extend(rows[va_end:])
    tr = np.asarray(idx["train"])
    lo, span = X[tr].min(axis=0), X[tr].max(axis=0) - X[tr].min(axis=0)
    span[span == 0] = 1.0
    Xs = (X - lo) / span
    out = {}
    for k, v in idx.items():
        v = np.asarray(v, int)
        frame = pd.DataFrame(Xs[v], columns=[f"feature_{d + 1}" for d in range(X.shape[1])])
        frame.insert(0, "ppt_id", pid[v])
        out[k] = (frame, pd.Series(y[v], name="y"))
    return out
