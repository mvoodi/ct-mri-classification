"""
ctmri.py — shared functions for the project
"Automatic CT vs MRI classification of medical images with ML and DL".

All notebooks (01-07) and the Streamlit app (app.py) import this module, so the
same reading / cleaning / normalisation code is used everywhere.

Short glossary
  * DICOM  — standard medical-image file format: one file = one slice + tags.
  * Series — one acquisition pass of a scanner (e.g. 150 axial slices).
  * Study  — one visit (exam); contains several series.
  * Modality — CT (X-ray computed tomography) or MR (magnetic resonance).
  * HU     — Hounsfield units, the absolute CT intensity scale (air -1000,
             water 0). MRI has no absolute intensity scale.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np

IMG_SIZE = 224          # size used for every model input
RANDOM_STATE = 42

# Words in SeriesDescription that indicate scout / localizer / non-tomographic
# images. These are not cross-sectional slices and are removed.
SCOUT_WORDS = ("scout", "localizer", "localiser", "topogram", "survey",
               "surview", "loc ", "3-plane", "3 plane", "tri-pilot",
               "pilot", "scanogram", "dose report", "screen save",
               "screensave", "protocol", "calibration", "cal ")

CLASSES = ["CT", "MR"]          # 0 = CT, 1 = MR

# ---------------------------------------------------------------------------
# 1. Reading DICOM
# ---------------------------------------------------------------------------


def _get(ds, name, default=None):
    """Safely read a DICOM attribute (missing / broken -> default)."""
    try:
        v = getattr(ds, name, default)
        return default if v is None else v
    except Exception:
        return default


def _num(ds, name):
    try:
        v = _get(ds, name, None)
        if v in (None, ""):
            return None
        return float(v)
    except Exception:
        return None


def _orientation(iop):
    """Slice plane from ImageOrientationPatient: AX / COR / SAG / OBL / ''."""
    try:
        r = np.array([float(x) for x in iop[:3]])
        c = np.array([float(x) for x in iop[3:6]])
        n = np.abs(np.cross(r, c))
        k = int(np.argmax(n))
        if n[k] < 0.8:
            return "OBL"
        return ("SAG", "COR", "AX")[k]
    except Exception:
        return ""


HEADER_FIELDS = [
    "path", "patient_id", "study_uid", "series_uid", "sop_uid", "modality",
    "series_description", "study_description", "body_part", "image_type",
    "manufacturer", "model_name", "field_strength", "kvp", "convolution_kernel",
    "scanning_sequence", "echo_time", "repetition_time", "rows", "cols",
    "samples_per_pixel", "photometric", "bits_stored", "n_frames",
    "slice_thickness", "spacing_between_slices", "pixel_spacing",
    "instance_number", "z", "orientation", "rescale_slope", "rescale_intercept",
    "series_date", "study_date", "patient_sex", "patient_age",
    "contrast_agent", "transfer_syntax", "file_size",
]


def read_header(path):
    """Read only the DICOM header (no pixel data). Returns dict or None."""
    import pydicom
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception:
        return None
    if "SOPInstanceUID" not in ds and "SeriesInstanceUID" not in ds:
        return None
    image_type = _get(ds, "ImageType", [])
    try:
        image_type = "\\".join(str(x) for x in image_type)
    except TypeError:
        image_type = str(image_type)
    pos = _get(ds, "ImagePositionPatient", None)
    try:
        z = float(pos[2]) if pos is not None else None
    except Exception:
        z = None
    ps = _get(ds, "PixelSpacing", None)
    try:
        ps = float(ps[0]) if ps is not None else None
    except Exception:
        ps = None
    try:
        ts = str(ds.file_meta.TransferSyntaxUID)
    except Exception:
        ts = ""
    return {
        "path": str(path),
        "patient_id": str(_get(ds, "PatientID", "")),
        "study_uid": str(_get(ds, "StudyInstanceUID", "")),
        "series_uid": str(_get(ds, "SeriesInstanceUID", "")),
        "sop_uid": str(_get(ds, "SOPInstanceUID", "")),
        "modality": str(_get(ds, "Modality", "")).upper(),
        "series_description": str(_get(ds, "SeriesDescription", "")),
        "study_description": str(_get(ds, "StudyDescription", "")),
        "body_part": str(_get(ds, "BodyPartExamined", "")).upper(),
        "image_type": image_type.upper(),
        "manufacturer": str(_get(ds, "Manufacturer", "")),
        "model_name": str(_get(ds, "ManufacturerModelName", "")),
        "field_strength": _num(ds, "MagneticFieldStrength"),
        "kvp": _num(ds, "KVP"),
        "convolution_kernel": str(_get(ds, "ConvolutionKernel", "")),
        "scanning_sequence": str(_get(ds, "ScanningSequence", "")),
        "echo_time": _num(ds, "EchoTime"),
        "repetition_time": _num(ds, "RepetitionTime"),
        "rows": int(_get(ds, "Rows", 0) or 0),
        "cols": int(_get(ds, "Columns", 0) or 0),
        "samples_per_pixel": int(_get(ds, "SamplesPerPixel", 1) or 1),
        "photometric": str(_get(ds, "PhotometricInterpretation", "")),
        "bits_stored": int(_get(ds, "BitsStored", 0) or 0),
        "n_frames": int(_get(ds, "NumberOfFrames", 1) or 1),
        "slice_thickness": _num(ds, "SliceThickness"),
        "spacing_between_slices": _num(ds, "SpacingBetweenSlices"),
        "pixel_spacing": ps,
        "instance_number": _num(ds, "InstanceNumber"),
        "z": z,
        "orientation": _orientation(_get(ds, "ImageOrientationPatient", None)),
        "rescale_slope": _num(ds, "RescaleSlope"),
        "rescale_intercept": _num(ds, "RescaleIntercept"),
        "series_date": str(_get(ds, "SeriesDate", "")),
        "study_date": str(_get(ds, "StudyDate", "")),
        "patient_sex": str(_get(ds, "PatientSex", "")),
        "patient_age": str(_get(ds, "PatientAge", "")),
        "contrast_agent": str(_get(ds, "ContrastBolusAgent", "")),
        "transfer_syntax": ts,
        "file_size": os.path.getsize(path),
    }


def find_dicom_files(root):
    """All files that look like DICOM below root (sorted)."""
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if low.endswith((".dcm", ".dicom")) or "." not in fn:
                files.append(os.path.join(dirpath, fn))
    return sorted(files)


def scan_headers(root, n_jobs=6, chunksize=256, log_every=10000):
    """Read the headers of every DICOM file below root in parallel.

    Files are opened read-only; the original DICOM data is never modified.
    """
    import time
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    paths = find_dicom_files(root)
    rows, bad, t0 = [], [], time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for i, (p, h) in enumerate(zip(paths, ex.map(read_header, paths,
                                                       chunksize=chunksize)), 1):
            if h is None:
                bad.append(p)
            else:
                rows.append(h)
            if i % log_every == 0:
                print(f"  {root}: {i}/{len(paths)} files ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows, columns=HEADER_FIELDS)
    return df, bad


def read_pixels(path):
    """Pixel data in physical units (HU for CT). 2-D float32 or None."""
    import pydicom
    try:
        ds = pydicom.dcmread(path, force=True)
        arr = ds.pixel_array.astype(np.float32)
    except Exception:
        return None
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            return None                     # colour screenshot, not a slice
        arr = arr[arr.shape[0] // 2]
    if arr.ndim != 2:
        return None
    slope = float(_get(ds, "RescaleSlope", 1) or 1)
    inter = float(_get(ds, "RescaleIntercept", 0) or 0)
    if str(_get(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr
    return arr * slope + inter


# ---------------------------------------------------------------------------
# 2. Normalisation (identical for CT and MR -> no modality hint in input)
# ---------------------------------------------------------------------------

def ct_window(hu, center=40, width=400):
    """Soft-tissue CT window to [0,1] — only for display (EDA)."""
    lo, hi = center - width / 2, center + width / 2
    return np.clip((hu - lo) / (hi - lo), 0, 1)


def normalize_universal(img, p_low=1, p_high=99):
    """Modality-agnostic normalisation used for ALL model inputs.

    Clip to the 1st-99th intensity percentile and rescale to [0,1]. CT and MR
    are treated identically, so the model cannot learn the *normalisation
    method* instead of the image content, and absolute HU values (which would
    reveal CT trivially) are removed.
    """
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def resize_square(img, size=IMG_SIZE):
    """Zero-pad to a square and resize to size x size (anti-aliased)."""
    from skimage.transform import resize
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), dtype=np.float32)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return resize(pad, (size, size), anti_aliasing=True,
                  preserve_range=True).astype(np.float32)


def preprocess(img, size=IMG_SIZE):
    """raw slice -> [0,1] -> size x size -> uint8."""
    x = resize_square(normalize_universal(img), size)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def load_any_image(file_or_path):
    """Load DICOM / PNG / JPG for prediction. Returns (2-D float32, tags|None)."""
    import io
    import pydicom
    from PIL import Image
    data = file_or_path.read() if hasattr(file_or_path, "read") else \
        Path(file_or_path).read_bytes()
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
            arr = arr[arr.shape[0] // 2]
        if arr.ndim == 2:
            slope = float(_get(ds, "RescaleSlope", 1) or 1)
            inter = float(_get(ds, "RescaleIntercept", 0) or 0)
            tags = {"Modality": str(_get(ds, "Modality", "")),
                    "SeriesDescription": str(_get(ds, "SeriesDescription", ""))}
            return arr * slope + inter, tags
    except Exception:
        pass
    img = Image.open(io.BytesIO(data)).convert("L")
    return np.asarray(img, dtype=np.float32), None


# ---------------------------------------------------------------------------
# 3. Series cleaning and slice selection
# ---------------------------------------------------------------------------

def series_reject_reason(s, min_slices=10):
    """Return the reason a series is rejected, or None if it is kept."""
    desc = f" {str(s['series_description']).lower()} "
    if s["modality"] not in ("CT", "MR"):
        return f"modality {s['modality'] or '?'} (not CT/MR)"
    if s["samples_per_pixel"] != 1:
        return "colour image (screenshot / report)"
    if "LOCALIZER" in s["image_type"] or any(w in desc for w in SCOUT_WORDS):
        return "scout / localizer"
    if "SECONDARY" in s["image_type"] and s["n_files"] < min_slices:
        return "secondary capture"
    if s["rows"] < 64 or s["cols"] < 64:
        return "image too small (<64 px)"
    if s["n_files"] < min_slices:
        return f"too few slices (<{min_slices})"
    return None


def choose_slices(paths_sorted, k=8, margin=0.15):
    """k slices evenly spaced in the central 70% of a series."""
    n = len(paths_sorted)
    if n == 0:
        return []
    a, b = int(n * margin), max(int(n * (1 - margin)) - 1, int(n * margin))
    idx = np.unique(np.linspace(a, b, num=min(k, b - a + 1)).round().astype(int))
    return [paths_sorted[i] for i in idx]


def is_almost_empty(img_u8, thr=0.97):
    """Nearly uniform slice (air / blank)?"""
    h = np.bincount(img_u8.ravel() // 8, minlength=32)
    return h.max() / h.sum() > thr or img_u8.std() < 3


def image_hash(img_u8):
    return hashlib.md5(img_u8.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# 4. Hand-crafted features for classical ML
# ---------------------------------------------------------------------------

def feature_names():
    names = ["mean", "std", "median", "p5", "p25", "p75", "p95",
             "skew", "kurtosis", "entropy", "frac_dark", "frac_bright",
             "body_mean", "body_std", "body_frac"]
    names += [f"hist_{i}" for i in range(16)]
    names += [f"glcm_{p}_{d}" for p in ("contrast", "homogeneity", "energy",
                                         "correlation") for d in (1, 3)]
    names += [f"lbp_{i}" for i in range(10)]
    names += ["edge_density", "grad_mean"]
    return names


def extract_features(img_u8):
    """51 features of one uint8 slice: intensity statistics, 16-bin
    histogram, GLCM texture (Haralick), LBP texture (Ojala) and edges."""
    from scipy import stats
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.filters import sobel

    x = img_u8.astype(np.float32) / 255.0
    flat = x.ravel()
    f = [flat.mean(), flat.std(), np.median(flat),
         *np.percentile(flat, [5, 25, 75, 95])]
    f += [float(stats.skew(flat)), float(stats.kurtosis(flat))]
    hist = np.bincount(img_u8.ravel(), minlength=256) / flat.size
    nz = hist[hist > 0]
    f += [float(-(nz * np.log2(nz)).sum())]
    f += [(flat < 0.05).mean(), (flat > 0.95).mean()]
    body = flat[flat > 0.1]
    f += [body.mean() if body.size else 0, body.std() if body.size else 0,
          body.size / flat.size]
    f += list(np.histogram(flat, bins=16, range=(0, 1))[0] / flat.size)

    q = (img_u8 // 32).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 2],
                        levels=8, symmetric=True, normed=True)
    for p in ("contrast", "homogeneity", "energy", "correlation"):
        v = graycoprops(glcm, p).mean(axis=1)
        f += [float(np.nan_to_num(v[0])), float(np.nan_to_num(v[1]))]

    lbp = local_binary_pattern(img_u8, P=8, R=1, method="uniform")
    f += list(np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / flat.size)

    g = sobel(x)
    f += [(g > 0.1).mean(), g.mean()]
    return np.asarray(f, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. Neural networks and Grad-CAM
# ---------------------------------------------------------------------------

def build_resnet18(pretrained=True):
    """ResNet18 with a 2-class head (transfer learning from ImageNet)."""
    import torch.nn as nn
    from torchvision import models
    if pretrained:
        try:
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception as e:
            warnings.warn(f"ImageNet weights unavailable ({e}); training from scratch.")
            m = models.resnet18(weights=None)
    else:
        m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def build_small_cnn():
    """Small 4-block CNN trained from scratch (baseline without transfer)."""
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                             nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    stem = nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
                         nn.BatchNorm2d(16), nn.ReLU(inplace=True))      # 128 -> 64
    return nn.Sequential(stem, block(16, 32), block(32, 64), block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128, 2))


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(img_u8):
    """uint8 HxW -> 1x3xHxW tensor with ImageNet normalisation."""
    import torch
    x = img_u8.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)
    x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return torch.from_numpy(x).unsqueeze(0)


def grad_cam(model, x, target_class=None, layer=None):
    """Grad-CAM (Selvaraju et al., 2017) on ResNet18.layer4.
    Returns (heat-map in [0,1] with the input size, class probabilities)."""
    import torch.nn.functional as F
    model.eval()
    acts, grads = {}, {}
    layer = layer if layer is not None else model.layer4
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        c = int(np.argmax(probs)) if target_class is None else target_class
        model.zero_grad()
        logits[0, c].backward()
        w = grads["g"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * acts["a"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                            align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h1.remove()
        h2.remove()
    return cam, probs


def overlay_cam(img_u8, cam, alpha=0.4):
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.stack([img_u8 / 255.0] * 3, axis=-1)
    return (np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 6. Parallel slice loading (used by notebook 02)
# ---------------------------------------------------------------------------

RAW_SAMPLE = 512        # raw pixel values kept per slice for intensity EDA


def load_slice_task(path):
    """Worker: read one slice, return (uint8 224x224 | None, raw-stats dict)."""
    raw = read_pixels(path)
    if raw is None:
        return None, {"status": "unreadable"}
    img = preprocess(raw)
    rng = np.random.default_rng(int(hashlib.md5(str(path).encode()).hexdigest()[:8], 16))
    sample = rng.choice(raw.ravel(), size=min(RAW_SAMPLE, raw.size), replace=False)
    st = {"status": "ok", "raw_min": float(raw.min()), "raw_max": float(raw.max()),
          "raw_p1": float(np.percentile(raw, 1)), "raw_p50": float(np.percentile(raw, 50)),
          "raw_p99": float(np.percentile(raw, 99)), "raw_h": raw.shape[0], "raw_w": raw.shape[1],
          "sample": sample.astype(np.float32)}
    if is_almost_empty(img):
        st["status"] = "almost empty"
    return img, st
