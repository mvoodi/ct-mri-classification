"""extra_checks.py — helpers for notebook 08 (checks added after the supervisor's review).

1. body_mask / split_body_background : the first background removal (same rule as nb 07);
   raw_body_mask / body_variants     : the corrected removal on raw pixels.
2. lung_fraction                     : finds CT slices that show lung, to match the body region.
3. export_variants                   : simulates PNG / JPEG export from the original DICOM pixels
                                       (viewer window, JPEG compression, crop, burned-in annotations).
Original DICOM files are only read.
"""
from __future__ import annotations

import io

import numpy as np
from scipy import ndimage as ndi

import ctmri

BODY_THRESHOLD = 20      # grey level (0-255) of the normalised slice, as in nb 07
EXPORTS = ["PNG, viewer window", "JPEG, quality 30", "PNG, cropped", "PNG, annotations",
           "JPEG + crop + annotations"]


# --- 1. background removal --------------------------------------------------

def body_mask(img_u8, raw_h, raw_w, thr=BODY_THRESHOLD):
    """threshold -> binary opening (2 iterations) -> fill holes -> largest component -> minus padding."""
    s = max(raw_h, raw_w)
    pad = np.ones((224, 224), bool)
    h, w = int(round(224 * raw_h / s)), int(round(224 * raw_w / s))
    pad[(224 - h) // 2:(224 - h) // 2 + h, (224 - w) // 2:(224 - w) // 2 + w] = False
    body = ndi.binary_fill_holes(ndi.binary_opening(img_u8 > thr, iterations=2))
    lab, n = ndi.label(body)
    if n > 0:
        sizes = ndi.sum(body, lab, range(1, n + 1))
        body = lab == (np.argmax(sizes) + 1)
    return body & ~pad


def split_body_background(img_u8, body):
    """(body only, background only) images; the removed part is set to 0."""
    b, g = img_u8.copy(), img_u8.copy()
    b[~body] = 0
    g[body] = 0
    return b, g


def raw_body_mask(raw, modality):
    """Body mask on the raw pixel grid (used for the corrected body-only test).

    CT: HU > -300, so air, the grey reconstruction circle and most of the table are left out.
    MR: difference from the background level (median of the four corners) > 8 % of the 1-99 %
    intensity range; this also handles subtraction images with a grey background.
    Then: opening -> largest component -> closing -> fill holes.
    """
    k = max(1, round(max(raw.shape) / 224))
    if modality == "CT":
        fg = raw > -300
    else:
        lo, hi = np.percentile(raw, [1, 99])
        c = max(4, min(raw.shape) // 20)
        corners = np.concatenate([raw[:c, :c].ravel(), raw[:c, -c:].ravel(), raw[-c:, :c].ravel(), raw[-c:, -c:].ravel()])
        bg = float(np.median(corners))
        fg = np.abs(ndi.gaussian_filter(raw, k) - bg) > 0.08 * max(hi - lo, 1e-6)
        ring = np.concatenate([fg[:c].ravel(), fg[-c:].ravel(), fg[:, :c].ravel(), fg[:, -c:].ravel()])
        if ring.mean() > 0.5:               # tissue reaches the image border: there is no background
            return np.ones(raw.shape, bool)
    fg = ndi.binary_opening(fg, iterations=2 * k)
    lab, n = ndi.label(fg)
    if n == 0:
        return np.zeros(raw.shape, bool)
    body = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    p = 4 * k
    body = np.pad(body, p)
    body = ndi.binary_fill_holes(ndi.binary_closing(body, iterations=3 * k))
    return body[p:-p, p:-p]


def body_variants(task):
    """(path, modality) -> dict of 224x224 uint8 images with the corrected mask.

    body      : normalised slice, background set to 0
    background: normalised slice, body set to 0
    renorm    : 1-99 % normalisation computed INSIDE the body only, background 0
                (the padding value can then no longer change the grey levels of the tissue)
    eroded    : as renorm, with the outer ~5 px of the body (at 224 px) removed
    """
    path, modality = task
    raw = ctmri.read_pixels(path)
    m = raw_body_mask(raw, modality)
    z = ctmri.normalize_universal(raw)

    def out(x):
        return (np.clip(ctmri.resize_square(x.astype(np.float32)), 0, 1) * 255).astype(np.uint8)

    def renorm(mm):
        if mm.sum() < 50:
            return np.zeros(raw.shape, np.float32)
        lo, hi = np.percentile(raw[mm], [1, 99])
        return np.where(mm, np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1), 0)

    k = max(1, round(max(raw.shape) / 224))
    er = ndi.binary_erosion(m, iterations=5 * k)
    return {"body": out(np.where(m, z, 0)), "background": out(np.where(m, 0, z)),
            "renorm": out(renorm(m)), "eroded": out(renorm(er)),
            "mask": out(m) > 127, "area": float(m.mean())}


# --- 2. body region of CT slices ---------------------------------------------

def lung_fraction(path):
    """Share of the body cross-section with lung-like density (-950..-500 HU), from raw CT pixels."""
    hu = ctmri.read_pixels(path)
    if hu is None:
        return np.nan
    hu = hu[::2, ::2]
    body = ndi.binary_opening(hu > -300, iterations=2)
    lab, n = ndi.label(body)
    if n == 0:
        return np.nan
    body = lab == (np.argmax(ndi.sum(body, lab, range(1, n + 1))) + 1)
    body = ndi.binary_fill_holes(body)
    lung = ndi.binary_opening(body & (hu > -950) & (hu < -500), iterations=1)
    return float(lung.sum() / max(body.sum(), 1))


# --- 3. simulated image export -------------------------------------------------

def _first(v):
    try:
        return float(v[0]) if hasattr(v, "__len__") and not isinstance(v, str) else float(v)
    except Exception:
        return None


def viewer_image(path):
    """8-bit image as a DICOM viewer shows it: the window stored in the header; if there is none,
    the soft-tissue window 40/400 for CT and the 1st-99th percentile for MR."""
    import pydicom
    ds = pydicom.dcmread(path, force=True)
    a = ctmri.read_pixels(path)
    c, w = _first(ds.get("WindowCenter")), _first(ds.get("WindowWidth"))
    source = "header"
    if c is None or w is None or w <= 1:
        source = "default"
        if ds.get("Modality") == "CT":
            c, w = 40.0, 400.0
        else:
            lo, hi = np.percentile(a, [1, 99])
            c, w = (lo + hi) / 2, max(hi - lo, 1e-3)
    return (np.clip((a - (c - w / 2)) / w, 0, 1) * 255).astype(np.uint8), source


def _annotate(img, rng):
    """Corner text, side marker, scale bar and arrow. The same generator for CT and MR, no modality words."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    w, h = im.size
    fs = max(9, int(min(w, h) * 0.035))
    f = ImageFont.load_default(size=fs)
    m = fs // 2
    d.text((m, m), f"Im: {rng.integers(1, 200)}/200\nSe: {rng.integers(1, 12)}", fill=255, font=f)
    d.text((w - 8 * fs, m), f"Case {rng.integers(100, 999)}\nZoom {rng.integers(90, 160)}%", fill=255, font=f)
    d.text((w - 2 * fs, h // 2), "L", fill=255, font=f)
    bar = int(w * 0.2)
    d.line([(m, h - 2 * m), (m + bar, h - 2 * m)], fill=255, width=max(1, fs // 6))
    d.text((m, h - 2 * m - int(1.4 * fs)), "5 cm", fill=255, font=f)
    x, y = int(w * rng.uniform(.35, .65)), int(h * rng.uniform(.35, .65))
    L = int(w * 0.1)
    d.line([(x + L, y + L), (x, y)], fill=255, width=max(2, fs // 5))
    d.polygon([(x, y), (x + fs, y + fs // 3), (x + fs // 3, y + fs)], fill=255)
    return np.asarray(im)


def _crop(img, rng):
    h, w = img.shape
    ch, cw = int(h * rng.uniform(.75, .9)), int(w * rng.uniform(.75, .9))
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    return img[y:y + ch, x:x + cw]


def _jpeg(img, quality):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))


def export_variants(task):
    """(idx, path) -> (5 x 224 x 224 uint8 model inputs in the order of EXPORTS, window source)."""
    idx, path = task
    v, source = viewer_image(path)
    rng = np.random.default_rng(1000 + int(idx))
    out = [v, _jpeg(v, 30), _crop(v, rng), _annotate(v, rng)]
    out.append(_jpeg(_annotate(_crop(v, rng), rng), 50))
    return np.stack([ctmri.preprocess(x.astype(np.float32)) for x in out]), source
