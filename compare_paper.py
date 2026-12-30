import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from qrshadow.experiment import evaluate, pixel_error, read_rows, score
from qrshadow.files import ROOT, load_json, read_image, save_json
from qrshadow.methods import Parameters, decode

PAPER = "https://doi.org/10.3390/electronics12194134"
METHODS = ("raw", "sauvola", "proposed", "chen2023_adapted")
EDGE_RATIOS = np.array([9, 11, 27, 11, 9], dtype=float) / 67


def estimate_module_width(gray):
    filtered = cv2.medianBlur(gray, 3)
    closed = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(closed, 30, 90) | cv2.Canny(cv2.equalizeHist(closed), 60, 150)
    estimates = []
    votes = []
    for oriented in (edges, edges.T):
        row, col = np.nonzero(oriented)
        if len(col) < 6:
            break
        start = np.flatnonzero(row[:-5] == row[5:])
        gaps = sliding_window_view(np.diff(col), 5)[start]
        spans = gaps.sum(axis=1)
        plausible = (spans >= 14) & (spans < min(gray.shape) / 3)
        start, gaps, spans = start[plausible], gaps[plausible], spans[plausible]
        relative_error = np.abs(gaps / spans[:, None] / EDGE_RATIOS - 1)
        valid = (relative_error.mean(axis=1) <= 0.2) & (relative_error.max(axis=1) <= 0.5)
        start, spans = start[valid], spans[valid]
        rr = row[start]
        cc = (col[start] + col[start + 5]) // 2
        widths = np.rint(spans / 7).astype(int)
        estimates.extend(widths)
        votes.append((rr, cc, widths))

    if len(votes) == 2:
        horizontal, vertical = votes
        best_count, best_width = 0, 0
        for width in np.unique(estimates):
            masks = []
            for axis, (rr, cc, widths) in enumerate(votes):
                keep = widths == width
                mask = np.zeros(gray.shape, np.uint8)
                coords = (rr[keep], cc[keep])
                mask[coords if axis == 0 else coords[::-1]] = 1
                kernel = np.ones((width + 1, width + 1), np.uint8)
                masks.append(cv2.dilate(mask, kernel))
            count = int(np.count_nonzero(masks[0] & masks[1]))
            if count > best_count:
                best_count, best_width = count, int(width)
        if best_count:
            return best_width, False
    return max(2, round(min(gray.shape) / 31)), True

def equalize(gray, module_width, scale, offset):
    width = max(3, 2 * int((3 * module_width * scale) / 2) + 1)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, width))
    background = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel)
    corrected = np.clip(200 * gray.astype(np.float32) / np.maximum(background, 1), 0, 255)
    local_mean = cv2.boxFilter(corrected, -1, (width, width), borderType=cv2.BORDER_REFLECT)
    return np.where(corrected > local_mean - offset, 255, 0).astype(np.uint8)


def evaluate_reference(record, gray, clean, scale, offset):
    start = perf_counter()
    module_width, fallback = estimate_module_width(gray)
    processed = equalize(gray, module_width, scale, offset)
    middle = perf_counter()
    result = decode(processed)
    end = perf_counter()
    return {
        **{name: record[name] for name in ("image", "qr_id", "family", "level")},
        "method": METHODS[-1],
        "success": int(result == record["payload"]),
        "wrong": int(bool(result) and result != record["payload"]),
        "pre_ms": (middle - start) * 1000,
        "decode_ms": (end - middle) * 1000,
        "bpe": pixel_error(processed, clean),
        "module_width": module_width,
        "fallback": int(fallback),
    }


def choose_settings(records):
    cache = [
        (record, read_image(ROOT / record["image"]), read_image(ROOT / record["clean"]))
        for record in records
    ]
    tuning = []
    for scale, offset in product((1.5, 2.0, 2.5), (0, 6, 12)):
        trial = [evaluate_reference(*item, scale, offset) for item in cache]
        stats = score(trial)
        tuning.append({"scale": scale, "offset": offset, **stats})
        print(f"dev scale={scale:g} offset={offset}: {sum(row['success'] for row in trial)}/260", flush=True)
    best = min(tuning, key=lambda row: (-row["success_rate"], row["bpe"]))
    return tuning, best


def pair_difference(samples, baseline, ids, rng):
    lookup = {code: index for index, code in enumerate(ids)}
    differences = np.array([
        row["proposed"] - row[baseline]
        for row in samples
    ])
    groups = np.bincount(
        [lookup[row["qr_id"]] for row in samples], weights=differences, minlength=len(ids)
    )
    draws = rng.integers(0, len(ids), size=(2000, len(ids)))
    low, high = np.quantile(groups[draws].sum(axis=1) / len(samples) * 100, (0.025, 0.975))
    return {
        "difference_pp": float(100 * differences.mean()),
        "ci95_pp": [float(low), float(high)],
        "proposed_only_correct": int((differences > 0).sum()),
        "baseline_only_correct": int((differences < 0).sum()),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(records, outcomes, methods):
    groups = {}
    for key, groups_in_order in (("family", ("clean", "dim", "linear", "spot", "step", "wave")),
                                 ("level", (0, 1, 2, 3))):
        groups[key] = {}
        for value in groups_in_order:
            group = [outcomes[row["image"]] for row in records if row[key] == value]
            groups[key][value] = {"n": len(group), **{m: sum(row[m] for row in group) for m in methods}}
    return groups


def wave_analysis(records, outcomes, ids):
    groups = {}
    for label, use_wave in (("wave", True), ("without_wave", False)):
        samples = [outcomes[row["image"]] for row in records if (row["family"] == "wave") == use_wave]
        groups[label] = {
            "n": len(samples),
            "correct": {method: sum(row[method] for row in samples) for method in METHODS},
            "paired_proposed_minus_chen": pair_difference(
                samples, METHODS[-1], ids, np.random.default_rng(91027)
            ),
        }
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "paper_comparison")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    manifest_path = ROOT / "data" / "manifest.json"
    config = load_json(ROOT / "configs" / "frozen.json")
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("The image manifest differs from the frozen experiment")
    records = load_json(manifest_path)
    dev = [row for row in records if row["split"] == "dev"]
    test = [row for row in records if row["split"] == "test"]
    assert len(dev) == 260 and len(test) == 960
    assert not {r["qr_id"] for r in dev} & {r["qr_id"] for r in test}
    ids = sorted({row["qr_id"] for row in test})
    assert len(ids) == 60
    assert all(sum(row["qr_id"] == code for row in test) == 16 for code in ids)
    params = Parameters(**config["parameters"])
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    tuning, best = choose_settings(dev)
    frozen = {"scale": best["scale"], "offset": best["offset"]}
    save_json(output / "development.json", {"grid": tuning, "selected": frozen})

    if args.development_only:
        return

    previous = {(row["image"], row["method"]): row for row in read_rows(
        ROOT / "results" / "test" / "per_image.csv"
    )}
    rows = {method: [] for method in METHODS}
    outcomes = {}
    for i, record in enumerate(test):
        key = record["image"]
        gray = read_image(ROOT / key)
        clean = read_image(ROOT / record["clean"])
        outcomes[key] = {"qr_id": record["qr_id"]}
        shift = i % len(METHODS)
        for method in METHODS[shift:] + METHODS[:shift]:
            if method == METHODS[-1]:
                row = evaluate_reference(record, gray, clean, **frozen)
            else:
                row = evaluate(record, method, params, gray, clean)
                earlier = previous[key, method]
                assert row["decoded"] == earlier["decoded"] and row["selected"] == earlier["selected"]
                # Synthetic payloads are unnecessary for the aggregate comparison.
                row.pop("decoded")
            rows[method].append(row)
            outcomes[key][method] = row["success"]
        if (i + 1) % 120 == 0:
            print(f"test {i+1}/{len(test)}", flush=True)

    totals = {
        method: {**score(entries), "correct": sum(r["success"] for r in entries)}
        for method, entries in rows.items()
    }
    report = {
        "paper": PAPER,
        "baseline": METHODS[-1],
        "manifest_sha256": config["manifest_sha256"],
        "opencv": cv2.__version__,
        "development_images": len(dev),
        "test_images": len(test),
        "test_code_ids": len(ids),
        "reference_settings": frozen,
        "reference_scale_fallback_count": sum(r["fallback"] for r in rows[METHODS[-1]]),
        "overall": totals,
        "grouped": describe(test, outcomes, METHODS),
        "wave_analysis": wave_analysis(test, outcomes, ids),
        "paired_proposed_minus_baseline": {
            method: pair_difference(list(outcomes.values()), method, ids, np.random.default_rng(91027))
            for method in METHODS if method != "proposed"
        },
    }
    for method, entries in rows.items():
        write_csv(output / f"{method}.csv", entries)
    save_json(output / "comparison.json", report)
    for name, data in totals.items():
        rate = (Decimal(data["correct"] * 100) / len(test)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        print(f"{name}: {data['correct']}/{len(test)} = {rate}%; {data['median_ms']:.2f} ms")
    print(output / "comparison.json")


if __name__ == "__main__":
    main()
