"""Threshold adjustment on the windowed external slices (Sections 3.10, 4.10 and 5.4; Table 12).

Uses the saved scores of the hold-out models; no model is trained or refitted.
Run from the repository root:  python threshold_analysis.py
Input:   results/tables/10_external_index.csv, results/tables/10_external_predictions.csv
Output:  results/tables/11_threshold_analysis.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent / "results" / "tables"
PREFIX = "saved models | png | "  # hold-out models, windowed PNG
N_BOOT, N_DRAWS, N_PER_CLASS = 1000, 200, 5


def balanced_accuracy(y, p, t):
    return ((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2


def best_threshold(y, p):
    """Threshold with the highest balanced accuracy (middle one if several are equal)."""
    u = np.unique(p)
    t = np.r_[u[0] - 1e-9, (u[1:] + u[:-1]) / 2, u[-1] + 1e-9]
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    score = ((len(pos) - np.searchsorted(pos, t)) / len(pos) + np.searchsorted(neg, t) / len(neg)) / 2
    ties = t[np.isclose(score, score.max(), atol=1e-12)]
    return ties[len(ties) // 2]


def patient_ci(y, p, t, patient):
    """95 % patient-bootstrap interval of the balanced accuracy at a fixed threshold."""
    rng = np.random.default_rng(0)
    names, g = np.unique(patient, return_inverse=True)
    k, hit = len(names), (p >= t) == y
    parts = [y == 1, hit & (y == 1), y == 0, hit & (y == 0)]
    counts = np.stack([np.bincount(g, w.astype(float), k) for w in parts], 1)
    s = counts[rng.integers(0, k, (N_BOOT, k))].sum(1)
    s = s[(s[:, 0] > 0) & (s[:, 2] > 0)]
    return np.percentile((s[:, 1] / s[:, 0] + s[:, 3] / s[:, 2]) / 2, [2.5, 97.5])


def main():
    index = pd.read_csv(TABLES / "10_external_index.csv")
    scores = pd.read_csv(TABLES / "10_external_predictions.csv")
    assert len(index) == len(scores)
    y = index["label"].to_numpy()  # 1 = MRI, 0 = CT
    collection = index["collection"].to_numpy()
    patient = index["patient_id"].astype(str).to_numpy()

    rows = []
    for column in [c for c in scores.columns if c.startswith(PREFIX)]:
        p = scores[column].to_numpy()
        t = best_threshold(y, p)
        low, high = patient_ci(y, p, t, patient)
        for source in np.unique(collection):
            a = collection == source  # threshold chosen here, tested on the other two collections
            rng = np.random.default_rng(0)
            ct, mr = np.unique(patient[a & (y == 0)]), np.unique(patient[a & (y == 1)])
            few = []
            for _ in range(N_DRAWS):
                pick_ct = np.isin(patient, rng.choice(ct, N_PER_CLASS, False)) & a & (y == 0)
                pick_mr = np.isin(patient, rng.choice(mr, N_PER_CLASS, False)) & a & (y == 1)
                q = pick_ct | pick_mr
                few.append(balanced_accuracy(y[~a], p[~a], best_threshold(y[q], p[q])))
            rows.append({
                "model": column.removeprefix(PREFIX),
                "bal_acc_0.5": balanced_accuracy(y, p, 0.5),
                "best_threshold": t,
                "bal_acc_best": balanced_accuracy(y, p, t),
                "ci_low": low,
                "ci_high": high,
                "threshold_from": source,
                "transferred_threshold": best_threshold(y[a], p[a]),
                "bal_acc_other_two": balanced_accuracy(y[~a], p[~a], best_threshold(y[a], p[a])),
                "ten_patients_median": np.median(few),
                "ten_patients_p2.5": np.percentile(few, 2.5),
                "ten_patients_p97.5": np.percentile(few, 97.5),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "11_threshold_analysis.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
