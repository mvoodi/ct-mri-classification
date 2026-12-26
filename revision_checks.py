"""Checks for the third revision: background-only external test and 10,000 bootstrap resamples.

Run from the project root (environment ctmri):  python revision_checks.py [background|bootstrap]
Nothing is trained on external data and no existing file is overwritten; output goes to results/revision/.

background : hold-out models on external slices in which the body is set to 0 (complement of the
             body mask of Section 3.8), threshold 0.5, slices with a visible body only
bootstrap  : repeats the confidence intervals of notebooks 06, 08 and 09 (same patients, same method) with 10,000 resamples;
             all other numbers must stay identical to the published tables
"""
import json
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import ctmri
import evaluation as ev
import extra_checks as ec

warnings.filterwarnings("ignore")
TAB, MOD, OUT = Path("results/tables"), Path("models"), Path("results/revision")
N_BOOT = 10_000


def patient_ci(y, p, patient, n=N_BOOT, seed=0):
    """95 % patient-bootstrap interval of balanced accuracy (counts per patient, threshold 0.5)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    names, g = np.unique(np.asarray(patient).astype(str), return_inverse=True)
    k, hit = len(names), (p >= 0.5) == y
    parts = [y == 1, hit & (y == 1), y == 0, hit & (y == 0)]
    t = np.stack([np.bincount(g, w.astype(float), k) for w in parts], 1)
    rng, stats = np.random.default_rng(seed), []
    for _ in range(0, n, 1000):
        s = t[rng.integers(0, k, (1000, k))].sum(1)
        s = s[(s[:, 0] > 0) & (s[:, 2] > 0)]
        stats.append((s[:, 1] / s[:, 0] + s[:, 3] / s[:, 2]) / 2)
    return np.percentile(np.concatenate(stats), [2.5, 97.5])


def background():
    import joblib
    import torch
    import torch.nn.functional as F

    meta = pd.read_csv(TAB / "10_external_index.csv")
    y, patient = meta.label.to_numpy(), meta.patient_id.astype(str).to_numpy()
    n = len(meta)
    bg, body = np.zeros((n, 224, 224), np.uint8), np.zeros(n)
    with ProcessPoolExecutor(3) as ex:
        for i, b in enumerate(ex.map(ec.body_variants, list(zip(meta.path, meta.modality)), chunksize=4)):
            bg[i], body[i] = b["background"], b["mask"].mean()
            if i % 500 == 0:
                print(i, "of", n, flush=True)
    visible = body >= 0.05
    empty = bg.reshape(n, -1).max(1) == 0        # the body fills the image: no background is left
    with ProcessPoolExecutor(3) as ex:
        X = np.nan_to_num(np.stack(list(ex.map(ctmri.extract_features, list(bg), chunksize=32))))

    mean = torch.tensor(ctmri.IMAGENET_MEAN)[None, :, None, None]
    std = torch.tensor(ctmri.IMAGENET_STD)[None, :, None, None]

    def rgb(b):
        return (torch.from_numpy(b).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1) - mean) / std

    def small(b):
        x = torch.from_numpy(b).unsqueeze(1).float().div(255)
        return (F.interpolate(x, size=128, mode="area") - 0.5) / 0.25

    def run(f, a):
        with torch.inference_mode():
            return np.concatenate([f(a[i:i + 64]).numpy() for i in range(0, len(a), 64)])

    net = ctmri.build_resnet18(True).eval()
    net.fc = torch.nn.Identity()
    ft = ctmri.build_resnet18(False)
    ft.load_state_dict(torch.load(MOD / "dl_resnet18_finetuned.pt", map_location="cpu"))
    ft.eval()
    cnn = ctmri.build_small_cnn()
    cnn.load_state_dict(torch.load(MOD / "dl_small_cnn_128.pt", map_location="cpu"))
    cnn.eval()

    # control: the saved clean slices must give the published scores, otherwise the order or model differs
    saved = pd.read_csv(TAB / "10_external_predictions.csv")
    clean = np.load("data_external/img_clean.npy", mmap_mode="r")
    pick = np.arange(0, n, 25)
    again = run(lambda b: F.softmax(ft(rgb(b)), 1)[:, 1], np.asarray(clean[pick]))
    diff = np.abs(again - saved["saved models | clean | ResNet18 fine-tuned"].to_numpy()[pick]).max()
    print(f"control: largest difference to the published clean scores {diff:.2e}")
    assert diff < 1e-3

    P = {"ResNet18 fine-tuned": run(lambda b: F.softmax(ft(rgb(b)), 1)[:, 1], bg),
         "Small CNN (scratch)": run(lambda b: F.softmax(cnn(small(b)), 1)[:, 1], bg),
         "ResNet18 features + LR": joblib.load(MOD / "dl_resnet18_features_lr.joblib").predict_proba(run(lambda b: net(rgb(b)), bg))[:, 1]}
    for m, f in [("Logistic Regression", "ml_logistic_regression"), ("Random Forest", "ml_random_forest"), ("SVM (RBF)", "ml_svm")]:
        P[m] = joblib.load(MOD / f"{f}.joblib").predict_proba(X)[:, 1]

    rows = []
    for m, p in P.items():
        for name, keep in [("visible body", visible), ("visible body and some background", visible & ~empty)]:
            for c in ["ALL"] + sorted(meta.collection.unique()):
                k = keep & (np.ones(n, bool) if c == "ALL" else meta.collection.eq(c).to_numpy())
                r = ev.metrics(y[k], p[k])
                lo, hi = patient_ci(y[k], p[k], patient[k])
                rows.append({"slices": name, "model": m, "collection": c,
                             **{q: round(r[q], 4) for q in ["balanced_accuracy", "recall_MR", "specificity_CT", "roc_auc", "errors", "n"]},
                             "ci": f"[{lo:.3f}, {hi:.3f}]"})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "12_external_background_only.csv", index=False)
    pd.DataFrame({"label": y, "collection": meta.collection, "body_share": body.round(4), "visible_body": visible,
                  "empty_background": empty, **P}).to_csv(OUT / "12_external_background_scores.csv", index=False)
    np.savez_compressed(OUT / "12_background_examples.npz", bg=bg[::150], label=y[::150])
    print(pd.crosstab(meta.modality, [visible, empty], colnames=["visible body", "empty background"]))
    print(res[res.collection == "ALL"].to_string(index=False))


def build_cache():
    """Technical: the image arrays of notebook 08 are no longer in data_prepared/cache_08. They are rebuilt with
    the same functions in results/revision/cache_08, row by row on disk (little memory); the other arrays are copied."""
    cache = OUT / "cache_08"
    cache.mkdir(exist_ok=True)
    for f in Path("data_prepared/cache_08").glob("*.npy"):
        if not (cache / f.name).exists():
            shutil.copy2(f, cache / f.name)
    meta = pd.read_csv("data_prepared/dataset_index.csv")
    n = len(meta)
    kinds = ["body", "background", "renorm", "eroded", "mask"]
    jobs = [({k: (f"img_{k}", (n, 224, 224), bool if k == "mask" else np.uint8) for k in kinds},
             ec.body_variants, list(zip(meta.path, meta.modality)), lambda r: r),
            ({"exports": ("exports", (n, 5, 224, 224), np.uint8)},
             ec.export_variants, list(zip(meta.idx, meta.path)), lambda r: {"exports": r[0]})]
    for files, fn, tasks, get in jobs:
        if all((cache / f"{f}.npy").exists() for f, _, _ in files.values()):
            continue
        out = {k: np.lib.format.open_memmap(cache / f"{f}.part", "w+", dtype=t, shape=s) for k, (f, s, t) in files.items()}
        with ProcessPoolExecutor(3) as ex:
            for i, r in enumerate(ex.map(fn, tasks, chunksize=4)):
                r = get(r)
                for k in out:
                    out[k][i] = r[k]
                if i % 500 == 0:
                    print("cache", list(files), i, "of", n, flush=True)
        for k in list(out):
            out.pop(k).flush()
        for f, _, _ in files.values():
            (cache / f"{f}.part").rename(cache / f"{f}.npy")
    return cache


def bootstrap():
    """Runs the original notebook cells; only the interval function and the output folder are replaced."""
    ev.patient_bootstrap = lambda df, col, metric="balanced_accuracy", n_boot=0, seed=0: tuple(patient_ci(df.label, df[col], df.patient_id))
    cache = build_cache()

    def cells(nb, idx, ns):
        src = json.loads(Path(nb).read_text(encoding="utf8"))["cells"]
        for i in idx:
            code = "".join(src[i]["source"])
            if nb.startswith("09"):
                code = code.replace("def boot_ci(p, n=1000)", "def boot_ci(p, n=10000)")
            if nb.startswith("08") and i == 7:    # technical: read the arrays from disk instead of filling the memory
                code = code.replace('np.load(CACHE / f"img_{k}.npy")', 'np.load(CACHE / f"img_{k}.npy", mmap_mode="r")')
                code = code.replace("return np.load(f)", 'return np.load(f, mmap_mode="r")')
            print(nb, i, flush=True)
            exec(code, ns)
            ns["TAB"] = OUT                       # after the first cell: write to results/revision
            if nb.startswith("08"):
                ns["CACHE"] = cache               # never write to data_prepared
            if nb.startswith("08") and i == 7:
                ns["TAB"] = TAB                   # cell 9 only reads published CV tables

    cells("08_matched_export_checks.ipynb", [1, 7, 9], ns := {"__name__": "nb08"})
    cells("08_matched_export_checks.ipynb", [11, 12, 17, 19, 23], ns)
    cells("09_export_training.ipynb", [1, 2], {"__name__": "nb09"})

    for f in ["08_matched_results", "08_occlusion_corrected", "08_body_only_corrected", "08_export_results", "09_export_trained_results"]:
        a, b = pd.read_csv(TAB / f"{f}.csv"), pd.read_csv(OUT / f"{f}.csv")
        same = a.drop(columns="ci").equals(b.drop(columns="ci"))
        print(f"{f}: everything except the intervals identical: {same}")
        if not same:
            d = a.drop(columns="ci").compare(b.drop(columns="ci"))
            print(d.to_string())

    need = [Path(f"results/{a}_predictions_{b}.csv") for a in ["oof", "test"] for b in ["ml", "dl"]]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        print("06_intervals.csv NOT computed, missing input:", missing)
        return
    names = pd.read_csv("results/oof_predictions_ml.csv").merge(pd.read_csv("results/oof_predictions_dl.csv").filter(regex="^(idx|p_)"), on="idx")
    test = pd.read_csv("results/test_predictions_ml.csv").merge(pd.read_csv("results/test_predictions_dl.csv").filter(regex="^(idx|p_)"), on="idx")
    rows = []
    for part, d in [("pooled OOF", names), ("hold-out", test)]:
        for c in [c for c in d.columns if c.startswith("p_") and "Dummy" not in c]:
            lo, hi = patient_ci(d.label, d[c], d.patient_id)
            r = ev.metrics(d.label, d[c])
            rows.append({"part": part, "model": c[2:], "balanced_accuracy": round(r["balanced_accuracy"], 4), "errors": r["errors"],
                         "n": r["n"], "ci": f"[{lo:.3f}, {hi:.3f}]"})
    pd.DataFrame(rows).to_csv(OUT / "06_intervals.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["background", "bootstrap"]
    if "background" in what:
        background()
    if "bootstrap" in what:
        bootstrap()
