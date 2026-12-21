"""evaluation.py — metrics, patient-level bootstrap and significance tests.

Positive class = MR (label 1), negative = CT (label 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def metrics(y, p, thr=0.5):
    """Slice-level metrics from true labels y and MR probabilities p."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "precision_MR": precision_score(y, yhat, zero_division=0),
        "recall_MR": recall_score(y, yhat, zero_division=0),          # sensitivity for MR
        "specificity_CT": tn / (tn + fp) if (tn + fp) else np.nan,     # recall for CT
        "f1_MR": f1_score(y, yhat, zero_division=0),
        "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "n": len(y), "errors": int(fp + fn), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return out


def series_level(df, prob_col):
    """Aggregate slices to series (mean probability) — one decision per series."""
    g = df.groupby("series_uid").agg(label=("label", "first"), p=(prob_col, "mean"),
                                     patient_id=("patient_id", "first"),
                                     collection=("collection", "first"))
    return g.reset_index()


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    den = 1 + z ** 2 / n
    c = (phat + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / den
    return (c - h, c + h)


def patient_bootstrap(df, prob_col, metric="balanced_accuracy", n_boot=2000, seed=0):
    """95 % CI by resampling *patients* (cluster bootstrap), not slices.
    Slices of the same patient are correlated, so slice-level CIs would be too narrow."""
    rng = np.random.default_rng(seed)
    pats = df.patient_id.unique()
    groups = {p: g for p, g in df.groupby("patient_id")}
    vals = []
    for _ in range(n_boot):
        s = pd.concat([groups[p] for p in rng.choice(pats, size=len(pats), replace=True)])
        if s.label.nunique() < 2 and metric in ("roc_auc", "balanced_accuracy"):
            continue
        vals.append(metrics(s.label, s[prob_col])[metric])
    vals = np.asarray(vals)
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def mcnemar(y, pa, pb, thr=0.5):
    """Exact McNemar test on paired predictions of two models (same samples)."""
    y = np.asarray(y)
    ca = (np.asarray(pa) >= thr).astype(int) == y
    cb = (np.asarray(pb) >= thr).astype(int) == y
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, float(p)


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for CV scores of 2 models."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def patient_permutation_test(df, pa, pb, metric="balanced_accuracy", n_perm=5000, seed=0):
    """Paired permutation test at patient level: swap the two models' predictions
    for a random subset of patients; two-sided p-value of the metric difference."""
    rng = np.random.default_rng(seed)
    obs = metrics(df.label, df[pa])[metric] - metrics(df.label, df[pb])[metric]
    groups = [g.index.values for _, g in df.groupby("patient_id")]
    A, B = df[pa].to_numpy(), df[pb].to_numpy()
    y = df.label.to_numpy()
    cnt = 0
    for _ in range(n_perm):
        a, b = A.copy(), B.copy()
        for idx in groups:
            if rng.random() < 0.5:
                pos = df.index.get_indexer(idx)
                a[pos], b[pos] = B[pos], A[pos]
        d = metrics(y, a)[metric] - metrics(y, b)[metric]
        cnt += abs(d) >= abs(obs) - 1e-12
    return float(obs), (cnt + 1) / (n_perm + 1)
