import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from .data import generate
from .files import ROOT, load_json, read_image, save_json
from .methods import METHODS, Parameters, decode, enhance

cv2.setNumThreads(1)
FIELDS = ["qr_id", "image", "family", "level", "method", "selected", "success", "wrong", "decoded", "pre_ms", "decode_ms", "bpe"]


def pixel_error(prediction, clean):
    predicted_black, black = prediction < 128, clean < 128
    return 0.5 * (float(np.mean(~predicted_black[black])) + float(np.mean(predicted_black[~black])))


def evaluate(record, name, p, image=None, clean=None):
    image = read_image(ROOT / record["image"]) if image is None else image
    clean = read_image(ROOT / record["clean"]) if clean is None else clean
    start = time.perf_counter()
    if name in ("proposed", "no_local", "no_guard"):
        from .structure import select_candidate
        processed, selected = select_candidate(image, p, use_local=name != "no_local", guarded=name != "no_guard")
    else:
        processed, selected = enhance(image, name, p), name
    middle = time.perf_counter()
    answer = decode(processed)
    finish = time.perf_counter()
    return {"qr_id": record["qr_id"], "image": record["image"], "family": record["family"],
            "level": record["level"], "method": name, "selected": selected, "success": int(answer == record["payload"]),
            "wrong": int(bool(answer) and answer != record["payload"]), "decoded": answer,
            "pre_ms": (middle - start) * 1000, "decode_ms": (finish - middle) * 1000,
            "bpe": pixel_error(processed, clean)}


def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score(rows):
    return {"n": len(rows), "success_rate": float(np.mean([float(r["success"]) for r in rows])),
            "wrong_rate": float(np.mean([float(r["wrong"]) for r in rows])),
            "bpe": float(np.mean([float(r["bpe"]) for r in rows])),
            "median_ms": float(np.median([float(r["pre_ms"]) + float(r["decode_ms"]) for r in rows])),
            "median_pre_ms": float(np.median([float(r["pre_ms"]) for r in rows]))}


def evaluate_set(records, methods, parameters, output, resume=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = read_rows(output) if resume else []
    completed = {(r["image"], r["method"]) for r in previous}
    mode = "a" if previous else "w"
    with output.open(mode, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not previous:
            writer.writeheader()
        for i, record in enumerate(records):
            image, clean = read_image(ROOT / record["image"]), read_image(ROOT / record["clean"])
            for method in methods:
                if (record["image"], method) in completed:
                    continue
                row = evaluate(record, method, parameters, image, clean)
                writer.writerow(row)
            stream.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(records):
                print(f"{output.stem}: {i + 1}/{len(records)} images", flush=True)
    return read_rows(output)


def candidates(method):
    base = Parameters()
    if method == "gamma":
        return [replace(base, gamma=v) for v in np.linspace(0.25, 0.85, 9)]
    if method == "clahe":
        return [replace(base, clahe_clip=c, clahe_grid=g) for c in (1.0, 2.0, 4.0) for g in (4, 8, 12)]
    if method == "sauvola":
        return [replace(base, sauvola_window=w, sauvola_k=k) for w in (25, 41, 65) for k in (0.1, 0.2, 0.3)]
    return [replace(base, tile_fraction=f, noise_scale=s) for f in (0.12, 0.18, 0.24) for s in (2.0, 3.0, 4.0)]


def tune(records):
    dev = [r for r in records if r["split"] == "dev"]
    cache = [(r, read_image(ROOT / r["image"]), read_image(ROOT / r["clean"])) for r in dev]
    selected = {}
    report = []
    for method in ("gamma", "clahe", "sauvola", "proposed"):
        best = None
        for index, params in enumerate(candidates(method)):
            rows = [evaluate(r, method, params, im, clean) for r, im, clean in cache]
            stats = score(rows)
            key = (-stats["success_rate"], stats["bpe"], index)
            if best is None or key < best[0]:
                best = key, params
            report.append({"method": method, "candidate": index, "parameters": asdict(params), **stats})
            save_json(ROOT / "results/development/tuning.json", report)
            print(f"dev {method} {index + 1}/9: {stats['success_rate']:.3f}", flush=True)
        selected[method] = asdict(best[1])
    p = Parameters(**selected["proposed"])
    merged = replace(p, gamma=selected["gamma"]["gamma"], clahe_clip=selected["clahe"]["clahe_clip"],
                     clahe_grid=selected["clahe"]["clahe_grid"], sauvola_window=selected["sauvola"]["sauvola_window"],
                     sauvola_k=selected["sauvola"]["sauvola_k"])
    manifest_hash = hashlib.sha256((ROOT / "data/manifest.json").read_bytes()).hexdigest()
    save_json(ROOT / "configs/frozen.json", {"parameters": asdict(merged), "manifest_sha256": manifest_hash,
              "selection": "development decode rate, then balanced pixel error, then candidate index",
              "created": datetime.now().isoformat(), "development_qr_count": len({r['qr_id'] for r in dev})})
    return merged


def provenance(stage):
    sources = {}
    for p in sorted((ROOT / "qrshadow").glob("*.py")):
        sources[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"stage": stage, "time": datetime.now().isoformat(), "python": sys.version,
            "executable": sys.executable, "numpy": np.__version__, "opencv": cv2.__version__,
            "platform": platform.platform(), "processor": platform.processor(), "source_sha256": sources}


def run(stage="all", resume=False):
    print("QR shadow experiment", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    print(f"Stage: {stage}", flush=True)
    manifest = ROOT / "data/manifest.json"
    if stage == "prepare" or not manifest.exists():
        records = generate()
        print(f"Prepared {len(records)} images", flush=True)
    else:
        records = load_json(manifest)
    save_json(ROOT / f"results/{stage}_environment.json", provenance(stage))
    if stage == "prepare":
        return
    if stage == "pilot":
        dev = [r for r in records if r["split"] == "dev" and int(r["qr_id"].split('_')[1]) < 4]
        rows = evaluate_set(dev, METHODS, Parameters(), ROOT / "results/development/pilot.csv")
        stats = {name: score([r for r in rows if r['method'] == name]) for name in METHODS}
        save_json(ROOT / "results/development/pilot_summary.json", stats)
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        return
    if stage in ("tune", "all") and not (ROOT / "configs/frozen.json").exists():
        tune(records)
    if stage == "tune":
        return
    if stage in ("test", "all"):
        frozen = load_json(ROOT / "configs/frozen.json")
        current_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if current_hash != frozen["manifest_sha256"]:
            raise ValueError("Dataset differs from the frozen development experiment")
        params = Parameters(**frozen["parameters"])
        selected = [r for r in records if r["split"] == "test"]
        evaluate_set(selected, METHODS, params, ROOT / "results/test/per_image.csv", resume)
        save_json(ROOT / "results/test/completed.json", provenance(stage))
    from .analysis import summarize
    summarize()
    print("Experiment complete. Results: results/test", flush=True)
