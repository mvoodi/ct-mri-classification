"""external_download.py — external test data from TCIA (public NBIA REST API, CC BY).

Collections: TCGA-LIHC (liver), TCGA-KIRC (kidney), CPTAC-CCRCC (kidney). None was used for training.
The sample is fixed before any model is run: every MR patient, at most 60 CT patients per collection,
up to 3 MR / 2 CT series per patient (random, fixed seed). Each series is downloaded, cleaned with the same
rules as the training data, and only 5 evenly spaced slices from its central 70 % are kept.
Run:  python external_download.py        (can be restarted; finished series are skipped)
"""
import io, json, random, shutil, time, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pydicom
import ctmri

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLLECTIONS = ["TCGA-LIHC", "TCGA-KIRC", "CPTAC-CCRCC"]
MAX_CT_PATIENTS, N_SERIES, K = 60, {"MR": 3, "CT": 2}, 5
OUT = Path("data_external"); RAW = OUT / "dicom"


def fetch(endpoint, to=None, **q):
    """Return the response, or write it to the file `to` (zip archives do not have to fit in memory)."""
    url = API + endpoint + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=300) as resp:
                if to is None: return resp.read()
                with open(to, "wb") as f: shutil.copyfileobj(resp, f, 1 << 20)
                return to
        except Exception:
            if attempt == 3: raise
            time.sleep(5 * 2 ** attempt)


def plan():
    f = OUT / "series_plan.json"
    if f.exists(): return json.loads(f.read_text(encoding="utf8"))
    rng, sel = random.Random(42), []
    for c in COLLECTIONS:
        s = json.loads(fetch("getSeries", Collection=c, format="json"))
        for mod in ("MR", "CT"):
            by = {}
            for x in s:
                d = f" {str(x.get('SeriesDescription', '')).lower()} "
                if x.get("Modality") == mod and 10 <= (x.get("ImageCount") or 0) <= 400 and not any(w in d for w in ctmri.SCOUT_WORDS):
                    by.setdefault(x["PatientID"], []).append(x)
            pats = sorted(by)
            if mod == "CT" and len(pats) > MAX_CT_PATIENTS: pats = sorted(rng.sample(pats, MAX_CT_PATIENTS))
            for p in pats:
                q = sorted(by[p], key=lambda x: x["SeriesInstanceUID"]); sel += rng.sample(q, min(N_SERIES[mod], len(q)))
    f.write_text(json.dumps(sel), encoding="utf8")
    return sel


def one(x):
    uid = x["SeriesInstanceUID"]; d = RAW / x["Collection"] / x["PatientID"] / uid; done = d / "done.json"
    if done.exists(): return json.loads(done.read_text(encoding="utf8"))
    d.mkdir(parents=True, exist_ok=True)
    rec = {"series_uid": uid, "patient_id": x["PatientID"], "collection": x["Collection"], "modality": x["Modality"]}
    try:
        z = zipfile.ZipFile(fetch("getImage", to=d / "series.zip", SeriesInstanceUID=uid))
        names = [n for n in z.namelist() if n.lower().endswith(".dcm")]; heads = []
        for n in names:
            h = pydicom.dcmread(io.BytesIO(z.read(n)), stop_before_pixels=True, force=True); heads.append((float(h.get("InstanceNumber") or 0), n, h))
        heads.sort(key=lambda t: t[:2]); h = heads[len(heads) // 2][2]
        s = {"series_description": str(h.get("SeriesDescription", "")), "modality": str(h.get("Modality", "")),
             "samples_per_pixel": int(h.get("SamplesPerPixel", 1) or 1), "image_type": "\\".join(map(str, h.get("ImageType", []) or [])).upper(),
             "n_files": len(names), "rows": int(h.get("Rows", 0) or 0), "cols": int(h.get("Columns", 0) or 0)}
        rec["reject"] = ctmri.series_reject_reason(s); rec["n_files"] = len(names); rec["files"] = []
        if rec["reject"] is None:
            for i, n in enumerate(ctmri.choose_slices([t[1] for t in heads], K)):
                p = d / f"{i}.dcm"; p.write_bytes(z.read(n)); rec["files"].append(p.as_posix())
    except Exception as e:
        return {**rec, "reject": f"download or read error: {type(e).__name__}: {e}", "files": []}     # retried on the next run
    z.close(); (d / "series.zip").unlink(); done.write_text(json.dumps(rec), encoding="utf8")
    return rec


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); P = plan(); t = time.time()
    print(len(P), "series,", round(sum(x.get("FileSize") or 0 for x in P) / 1e9, 1), "GB to stream", flush=True)
    recs = []
    with ThreadPoolExecutor(8) as ex:
        for i, j in enumerate(as_completed([ex.submit(one, x) for x in P]), 1):
            recs.append(j.result())
            if i % 25 == 0: print(i, round(time.time() - t), "s", flush=True)
    recs.sort(key=lambda r: (r["collection"], r["modality"], r["patient_id"], r["series_uid"]))
    (OUT / "series_result.json").write_text(json.dumps(recs), encoding="utf8")
    print("finished; errors:", sum(str(r["reject"]).startswith("download") for r in recs))
