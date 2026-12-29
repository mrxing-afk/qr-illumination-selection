import csv
import json
from pathlib import Path
import argparse
import numpy as np

root = Path(__file__).resolve().parent


def read_table(name):
    with (root / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
truth = {r["image"]: r for r in manifest if r["split"] == "test"}
ids = sorted(set(r["qr_id"] for r in truth.values()))
assert len(truth) == 960 and len(ids) == 60
results = {name: {} for name in truth}
for row in read_table("test/per_image.csv"):
    key = row["image"]
    q = truth[key]
    assert int(row["level"]) == q["level"] and row["qr_id"] == q["qr_id"]
    assert row["method"] not in results[key]
    assert int(row["success"]) == int(q["payload"] == row["decoded"])
    assert int(row["wrong"]) == int(bool(row["decoded"]) and q["payload"] != row["decoded"])
    results[key][row["method"]] = int(row["success"])
assert all(len(v) == 9 for v in results.values())
draw = np.random.default_rng(91027).integers(0, len(ids), (2000, len(ids)))
paired = {r["baseline"]: r for r in read_table("test/paired.csv")}


def compare(level, base):
    group = [name for name, q in truth.items() if level is None or q["level"] == level]
    total = np.array([[results[k]["proposed"], results[k][base]] for k in group])
    diff = total[:, 0] - total[:, 1]
    grouped = np.array(
        [sum(diff[i] for i, k in enumerate(group) if truth[k]["qr_id"] == j) for j in ids]
    )
    assert all(sum(truth[k]["qr_id"] == j for k in group) == len(group) // len(ids) for j in ids)
    low, high = np.quantile(grouped[draw].sum(axis=1) / len(group), [0.025, 0.975])
    if level is None:
        v = paired[base]
        assert np.allclose(
            [diff.mean(), low, high], [float(v[x]) for x in ("difference", "ci_low", "ci_high")]
        )
        assert (int(v["rescued"]), int(v["harmed"])) == ((diff > 0).sum(), (diff < 0).sum())
    return dict(
        level=level,
        baseline=base,
        n=len(group),
        correct=total.sum(axis=0).tolist(),
        rescued=int((diff > 0).sum()),
        harmed=int((diff < 0).sum()),
        delta_pp=100 * diff.mean(),
        paired95_pp=[100 * low, 100 * high],
        ids_win_tie_loss=[
            int((grouped > 0).sum()),
            int((grouped == 0).sum()),
            int((grouped < 0).sum()),
        ],
        none_correct=sum(
            not any(results[k][c] for c in ("raw", "global_norm", "sauvola", "local_norm"))
            for k in group
        ),
    )


def compare_levels():
    report = [compare(None, b) for b in paired] + [
        compare(l, b) for l in (1, 2, 3) for b in ("raw", "sauvola")
    ]
    for row in report:
        if row["baseline"] in ("raw", "sauvola"):
            print(
                row["baseline"],
                "level",
                row["level"],
                row["correct"],
                "delta (pp)",
                round(row["delta_pp"], 2),
                "95%",
                np.round(row["paired95_pp"], 2).tolist(),
            )
    (root / "results/review").mkdir(parents=True, exist_ok=True)
    (root / "results/review/paired_by_level.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


def check_tuning(replay=False):
    from itertools import product
    from qrshadow.files import load_json, read_image
    from qrshadow.experiment import evaluate, score
    from qrshadow.methods import Parameters

    frozen = load_json(root / "configs/frozen.json")["parameters"]
    rows = load_json(root / "results/development/selector_tuning.json")
    grid = list(product((0.12, 0.18, 0.24), (2, 3, 4)))
    assert len(rows) == len(grid)
    dev = [r for r in manifest if r["split"] == "dev"]
    assert len(dev) == 260
    if replay:
        cache = [(r, read_image(root / r["image"]), read_image(root / r["clean"])) for r in dev]
    for i, (fraction, scale) in enumerate(grid):
        row = rows[i]
        expected = {**frozen, "tile_fraction": fraction, "noise_scale": scale}
        assert row["candidate"] == i and row["n"] == len(dev)
        assert row["parameters"] == expected
        if replay:
            params = Parameters(**expected)
            stats = score(
                [evaluate(r, "proposed", params, image, clean) for r, image, clean in cache]
            )
            for key in ("success_rate", "wrong_rate", "bpe"):
                np.testing.assert_allclose(stats[key], row[key], rtol=0, atol=1e-10)
            print(f"dev {i+1}/9: {round(stats['success_rate']*len(dev))}/{len(dev)}", flush=True)
    best = min(rows, key=lambda row: (-row["success_rate"], row["bpe"], row["candidate"]))
    assert best["parameters"] == frozen
    print("Best development result:", round(best["success_rate"] * len(dev)), "/", len(dev))


def check_windows():
    from qrshadow.files import ROOT, read_image, load_json, save_json
    from qrshadow.methods import Parameters, sauvola, decode
    from qrshadow.fast_structure import score_candidates
    import cv2

    cv2.setNumThreads(1)
    base = ROOT / "results/phone_examples"
    info = load_json(base / "summary.json")
    params = Parameters(**load_json(ROOT / "configs/frozen.json")["parameters"])
    k = params.sauvola_k
    assert k == 0.3
    out = []
    native = {}
    for sm in info.get("samples", [{"sample": "bright"}, {"sample": "dark"}]):
        key = sm["sample"]
        if key not in ("bright", "dark"):
            raise ValueError("Unknown sample")
        image = read_image(base / f"{key}_input.png")
        images, scores = score_candidates(image, params)
        correct = {name: decode(im) == info["ground_truth"] for name, im in images.items()}
        native[key] = {
            "scores": scores,
            "selected": max(scores, key=scores.get),
            "correct": correct,
        }
        if "candidate_diagnostic" in sm:
            for name in images:
                assert np.isclose(scores[name], sm["scores"][name], atol=1e-10, rtol=0)
                assert correct[name] == sm["candidate_diagnostic"][name]["matches_ground_truth"]
            assert native[key]["selected"] == sm["selected"]
        print(key, native[key])
        for side in [None, 430, 256]:
            crop = (
                image
                if side is None
                else cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
            )
            for win in (25, 41, 65):
                processed = sauvola(crop, win, k)
                text = decode(processed)
                ok = text == info["ground_truth"]
                print(side, win, ok, bool(text))
                if win == 25 and "correct" in sm and "resize_check" in info:
                    if side is None:
                        assert np.array_equal(processed, read_image(base / f"{key}_sauvola.png"))
                        assert ok == sm["correct"]["sauvola"]
                    else:
                        assert ok == next(
                            x["correct"]["sauvola"]
                            for x in info["resize_check"]
                            if x["sample"] == key and x["size"] == side
                        )
                out.append(
                    dict(
                        sample=key,
                        side=side or "original",
                        window=win,
                        k=k,
                        matched=ok,
                        nonempty=bool(text),
                    )
                )
    save_json(base / "candidate_check.json", native)
    save_json(base / "window_check.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phone", action="store_true", help="Check the optional local screen photographs"
    )
    parser.add_argument(
        "--replay-tuning", action="store_true", help="Replay nine combinations on development data"
    )
    args = parser.parse_args()
    if args.phone and not (root / "results/phone_examples/summary.json").is_file():
        parser.error("Local photos required. See README.md for the optional --phone input format.")
    check_tuning(args.replay_tuning)
    compare_levels()
    if args.phone:
        check_windows()
