"""Check published tables and aggregate paired image outcomes using the standard library."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import mean, median, stdev

from .paths import ROOT

RESULTS = ROOT / "results"
LN = RESULTS / "layernorm"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def table(key, expected):
    rows = list(records(RESULTS / (key + ".csv")))
    check(len(rows) == expected and all(None not in r and None not in r.values() for r in rows), key)
    return rows


def groups(rows, *fields):
    by_key = defaultdict(list)
    for row in rows:
        by_key[tuple(row[k] for k in fields)].append(row)
    return by_key


def deltas(items, key, diff, control):
    for r in items:
        actual = D(r[key]) - D(control[key])
        check(actual == D(r[diff]), f"{key} delta differs from control {r}")


def sampling():
    fixed = table("sampling/fixed", 64)
    check(len(groups(fixed, "model", "bits", "method", "optim_size")) == 64, "Fixed sampling grid")
    check(
        all(r["iters_per_block"] == "2000" and D(r["top5"]) >= D(r["top1"]) for r in fixed),
        "Fixed sampling",
    )
    nested = table("sampling/nested", 64)
    for (model, bits), rows in groups(nested, "model", "bits").items():
        stats = {}
        for (name,), part in groups(rows, "method").items():
            scores = {int(r["images"]): D(r["mean_top1"]) for r in part}
            check(set(scores) == {1000, 2000, 3000, 4000}, "Sample sizes")
            # A displayed mean can differ by 0.0005 pp after independent rounding.
            check(
                all(abs(D(r["mean_1k_to_4k"]) - mean(scores.values())) <= D("0.00051") for r in part),
                "Sampling means",
            )
            stats[name] = scores
        gap = [
            stats["Class-wise random"][k] - stats["Global random"][k] for k in (1000, 2000, 3000, 4000)
        ]
        if bits == "W2A3":
            check(gap[0] == max(gap) and min(gap) > 0, "Sampling comparison")
        print(model, bits, "classwise - global (1K to 4K, pp)", *(f"{g:+.3f}" for g in gap))
    for key, part in groups(table("sampling/class_error", 24), "bits").items():
        columns = ["top1_2k", "top1_3k", "top1_4k"]
        stats = {
            k[0]: [D(r[col]) for r in rows for col in columns]
            for k, rows in groups(part, "method").items()
        }
        mixed = [
            x - y
            for x, y in zip(stats["Class-wise mixed error"], stats["Class-wise random"], strict=True)
        ]
        print(key[0], f"mixed - classwise {mean(mixed):+.3f} pp")
    for part in groups(table("sampling/global_error", 24), "model", "bits").values():
        deltas(part, "top1", "delta_pp", next(r for r in part if r["method"] == "Random baseline"))


def calibration():
    items = table("calibration/size", 5)
    check(sorted(int(r["images"]) for r in items) == [16, 32, 64, 128, 256], "Calibration sizes")
    exact = table("calibration/exact_kl", 20)
    for part in groups(exact, "model", "bits").values():
        base = next(r for r in part if r["method"] == "Random")
        for phase in ("calibrated", "final"):
            deltas([r for r in part if r != base], phase + "_top1", phase + "_delta_pp", base)
    for (key,), part in groups(exact, "method").items():
        if key == "Random":
            continue
        before = mean(D(r["calibrated_delta_pp"]) for r in part)
        after = [D(r["final_delta_pp"]) for r in part]
        print(f"Exact-KL {key}: {before:+.3f} -> {mean(after):+.3f} pp, {sum(v>0 for v in after)}/4")


def activations():
    for key, count in [
        ("activation/quantizers", 16),
        ("activation/transfers", 20),
        ("activation/high_bits", 8),
        ("attention/mosf", 12),
        ("attention/top_split", 12),
    ]:
        for (model, bits), part in groups(table(key, count), "model", "bits").items():
            deltas(part, "top1", "delta_pp", part[0])
            deltas(part, "top5", "delta_top5_pp", part[0])
            if key == "activation/quantizers":
                best = max(part, key=lambda r: D(r["top1"]))
                check(best["method"] == "AdaLog", "Activation result")
                print(model, bits, "AdaLog vs Uniform", best["delta_pp"], "pp")
    nmse = table("attention/nmse", 4)
    split = groups(table("attention/top_split", 12), "model", "bits")
    for r in nmse:
        adaptive = next(x for x in split[r["model"], r["bits"]] if x["method"] == "AdaLog+ adaptive")
        distribution = list(map(int, adaptive["delta_counts"].split("/")))
        check(
            sum(distribution) == 12 and sum(distribution[1:]) == int(r["split_layers"]),
            "Top-Split layers",
        )
        check(
            D(r["mean_change_pct"]) < 0 and D(adaptive["delta_pp"]) == D(r["delta_pp"]) < 0,
            "NMSE vs accuracy",
        )
    for part in groups(table("attention/oracle", 76), "model", "bits").values():
        (baseline,) = [D(x["value"]) for x in part if x["metric"] == "top1_pct"]
        check(
            all(0 <= baseline + D(x["value"]) <= 100 for x in part if x["metric"] == "delta_pp"),
            "Oracle range",
        )
    print("Top-Split: lower NMSE and lower Top-1 in 4/4 conditions")


def reconstruction():
    for key, n in [("ratio", 14), ("structure", 11)]:
        for (bits,), part in groups(table("reconstruction/" + key, n), "bits").items():
            base = next(
                x for x in part if x.get("alpha") == "0.500" or x.get("method") == "Original LS-ViT 1:1"
            )
            deltas(part, "top1", "delta_pp", base)
            if key == "ratio":
                best = max(part, key=lambda x: D(x["top1"]))
                print(bits, "best alpha", best["alpha"], "gain", best["delta_pp"], "pp")
    for row in table("reconstruction/famo", 4):
        check(D(row["famo_top1"]) - D(row["fixed_top1"]) == D(row["delta_pp"]), "FAMO")
    for row in table("reconstruction/fitting", 2):
        check(D(row["independent_nmse"]) > D(row["joint_nmse"]), "Joint NMSE")
    check(all(int(r["modules"]) == 13 for r in table("reconstruction/gradient", 6)), "Module count")


def pcfo():
    for r in table("pcfo/gate", 3):
        go = D(r["median_delta_rho"]) >= D("0.05") and 10 * int(r["wins"]) >= 7 * int(r["blocks"])
        check(go == (r["decision"] == "Go"), "Gate")
    for (bits,), part in groups(table("pcfo/control", 8), "bits").items():
        deltas(part, "top1", "delta_pp", next(x for x in part if not D(x["beta"])))
        print(bits, "PCFO best", max(D(x["delta_pp"]) for x in part), "pp")
    for row in table("pcfo/cost", 4):
        check(abs(D(row["seconds"]) / 3600 - D(row["hours"])) < D("0.0051"), "Time conversion")
    combined = table("pcfo/combined", 4)
    deltas(combined, "top1", "cumulative_pp", combined[0])
    for prev, item in zip(combined, combined[1:]):
        deltas([item], "top1", "step_pp", prev)
    search = groups(table("pcfo/search", 18), "stage")
    alpha, pc = search["alpha",], search["pcfo",]
    check(
        len({r["alpha"] for r in alpha}) == len({(r["beta"], r["lambda"]) for r in pc}) == 9,
        "Search grid",
    )
    deltas(alpha, "top1", "delta_pp", combined[1])
    deltas(pc, "top1", "delta_pp", combined[2])
    chosen = max(alpha, key=lambda r: D(r["top1"]))
    best = max(pc, key=lambda r: D(r["top1"]))
    check(chosen["top1"] == combined[2]["top1"] and best["top1"] == combined[3]["top1"], "W2A3 winners")
    check(all(r["alpha"] == chosen["alpha"] for r in pc), "PCFO control")
    changes = sorted(D(r["delta_pp"]) for r in pc)
    print(
        "W2A3 PCFO",
        chosen["top1"],
        "->",
        best["top1"],
        "%, combined",
        combined[-1]["cumulative_pp"],
        "pp",
    )
    print(f"PCFO min {changes[0]:+.3f}, median {median(changes):+.3f}, max {changes[-1]:+.3f} pp")
    check(
        (min(changes), median(changes), max(changes)) == (D(".130"), D(".270"), D(".680")), "Appendix A"
    )


def layernorm():
    settings = json.loads((LN / "setting.json").read_text(encoding="utf-8"))
    summary = json.loads((LN / "summary.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((ROOT / "src/layernorm.py").read_bytes()).hexdigest()
    check(settings["program_sha256"] == digest, "Experiment script hash (check line endings)")
    repeat = json.loads((LN / "repeat.json").read_text(encoding="utf-8"))
    for part in ("paired", "ranges", "calibration"):
        check(
            hashlib.sha256((LN / (part + ".csv")).read_bytes()).hexdigest() == repeat[part + "_sha256"],
            part,
        )
    sample = table("layernorm/calibration", 384)
    check(
        all(
            len({r["relative_image"].split("/")[1] for r in rs}) == 128
            for rs in groups(sample, "seed").values()
        ),
        "128 calibration classes per seed",
    )
    rows = summary["top1_percent"]
    for item, record in zip(rows, table("layernorm/accuracy", 6), strict=True):
        check(all(float(record[k]) == v for k, v in item.items()), "LayerNorm accuracy table")
    check(
        summary["predictions_sha256"]
        == json.loads((LN / "repeat.json").read_text())["predictions_sha256"],
        "Repeated evaluation hash",
    )
    keys = [(r["seed"], r["block"]) for r in rows]
    check(len(set(keys)) == len(rows) == 6, "Expected three seeds per block")
    hist = {k: Counter() for k in keys}
    # Keep all three decisions for each validation image together.
    patterns = {b: Counter() for b in (0, 11)}
    for r in records(LN / "correctness.csv"):
        for b in patterns:
            changes = tuple(
                int(r[f"{s}_{b}_channel"]) - int(r[f"{s}_{b}_tensor"]) for s in settings["seeds"]
            )
            patterns[b][changes] += 1
        check(len(r) == 13 and set(r.values()) <= {"0", "1"}, "0/1 correctness mask")
        for s, b in hist:
            hist[s, b][r["fp"], r[f"{s}_{b}_tensor"], r[f"{s}_{b}_channel"]] += 1
    pairs = list(records(LN / "paired.csv"))
    check(len(pairs) == 48, "Expected 8 paired counts for 6 settings")
    for r in pairs:
        key = (int(r["seed"]), int(r["block"]))
        m = (r["fp"], r["tensor"], r["channel"])
        check(hist[key][m] == int(r["images"]), f"Pair mismatch {key} {m}")
    ranges = list(records(LN / "ranges.csv"))
    print("LayerNorm / one A3 output at a time, all other operations FP32")
    for row in rows:
        s, b = row["seed"], row["block"]
        group = hist[s, b]
        check(sum(group.values()) == summary["validation"] == 50000, "Validation count")
        numbers = [sum(v for k, v in group.items() if k[j] == "1") for j in range(3)]
        for name, n in zip(("fp", "tensor", "channel"), numbers):
            check(row[name] == n / 500, name)
        gain = sum(v for k, v in group.items() if k[1:] == ("0", "1"))
        loss = sum(v for k, v in group.items() if k[1:] == ("1", "0"))
        check((gain - loss) / 500 == row["delta_pp"], "Paired difference")
        spans = [float(r["span"]) for r in ranges if int(r["seed"]) == s and int(r["block"]) == b]
        check(len(spans) == 192, "Channel count")
        print(
            f"  seed {s}  block {b:2d}  FP {numbers[0]/500:.3f}  tensor {numbers[1]/500:.3f}  "
            f"channel {numbers[2]/500:.3f}  +{gain} / -{loss}   max/median span {max(spans)/median(spans):.2f}"
        )
    for b in (0, 11):
        wins, losses = patterns[b][(1, 1, 1)], patterns[b][(-1, -1, -1)]
        check(sum(patterns[b].values()) == 50000, "Paired image count")
        check((wins, losses) == {0: (2590, 862), 11: (629, 496)}[b], "Report p. 13, consistent changes")
        print(f"  block {b:2d}  wrong to right in all three seeds {wins:,}  right to wrong {losses:,}")
        gaps = [r["delta_pp"] for r in rows if r["block"] == b]
        print(f"  block {b:2d}  paired change {mean(gaps):+.3f} pp   sample SD {stdev(gaps):.3f} pp")


def verify(rerun=None):
    print("Reanalysis of reported experiments")
    for section in (sampling, calibration, activations, reconstruction, pcfo, layernorm):
        section()
    print("All seven experiment groups passed.")
    if rerun:
        local = ROOT / rerun
        expected = json.loads((LN / "summary.json").read_text(encoding="utf-8"))
        with (local / "predictions.csv").open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == expected["predictions_sha256"],
                "Predictions differ. Check weights, preprocessing, class order and environment.",
            )
        for name in ("paired", "accuracy", "ranges", "calibration", "correctness"):
            file = name + ".csv"
            check((local / file).read_bytes() == (LN / file).read_bytes(), file)
        print("New evaluation matched all predictions and five measurement tables.")
