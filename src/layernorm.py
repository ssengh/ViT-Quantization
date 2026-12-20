"""One-layer A3 intervention on pretrained DeiT-Tiny. Weight and other activation paths are FP32."""

import csv
import datetime as dt
import random
import time
from collections import Counter
from pathlib import Path

import timm
import torch

from .dataset import loader, model_and_transform
from .paths import hash_file, project_path, write_json
from .sampling import ImageRecord as Sample

SEEDS = (3407, 3408, 3409)
BLOCKS = (0, 11)


def dump(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def datestr():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def images(folder):
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"})


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    out = project_path(args.output)
    if out.is_relative_to(project_path("results")):
        raise ValueError("Use a fresh directory outside results/")
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose a fresh --output for a new evaluation")
    device = torch.device(args.device)
    data = Path(args.data_root)
    model, tf, whash = model_and_transform("deit_tiny", seed=SEEDS[0])
    model = model.to(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = dict(
        start_utc=datestr(),
        data="ILSVRC2012",
        task="One norm1 output at a time, 3-bit affine min-max with zero, frozen FP32 elsewhere",
        blocks=BLOCKS,
        seeds=SEEDS,
        calibration_per_seed=128,
        batch=args.batch,
        device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        timm=timm.__version__,
        cuda=torch.version.cuda,
        transform=str(tf),
        checkpoint_sha256=whash,
        program_sha256=hash_file(Path(__file__)),
    )
    print(config, flush=True)
    write_json(out / "setting.json", config)
    classes = sorted(p.name for p in (data / "val").iterdir() if p.is_dir() and p.name.startswith("n"))
    if len(classes) != 1000:
        raise ValueError("Need 1000 ImageNet classes in val/")
    val = []
    for i, c in enumerate(classes):
        names = images(data / "val" / c)
        if len(names) != 50:
            raise ValueError(f"Expected 50 validation images in {c}")
        val.extend(Sample("val/" + c + "/" + name, i) for name in names)

    def batches(records):
        return loader(data, records, tf, args.batch, device, args.workers)

    manifest = []
    ranges = []
    grids = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        calib = []
        for i in rng.sample(range(1000), 128):
            c = classes[i]
            name = rng.choice(images(data / "train" / c))
            path = f"train/{c}/{name}"
            manifest.append(dict(seed=seed, relative_image=path))
            calib.append(Sample(path, i))
        extrema = {i: [] for i in BLOCKS}

        def observer(i):
            def collect(layer, inputs, z):
                extrema[i].append((z.amin((0, 1)), z.amax((0, 1))))

            return collect

        hooks = [model.blocks[i].norm1.register_forward_hook(observer(i)) for i in BLOCKS]
        for x, _ in batches(calib):
            model(x.to(device))
        for h in hooks:
            h.remove()
        for i in BLOCKS:
            lo = torch.stack([v[0] for v in extrema[i]]).amin(0).clamp_max(0)
            hi = torch.stack([v[1] for v in extrema[i]]).amax(0).clamp_min(0)
            assert lo.numel() == 192 and (hi > lo).all()
            for k, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
                ranges.append(dict(seed=seed, block=i, channel=k, lo=a, hi=b, span=b - a))
            for mode, l, h in [("tensor", lo.min(), hi.max()), ("channel", lo, hi)]:
                scale = (h - l) / 7
                zero = (-l / scale).round().clamp(0, 7)
                grids[seed, i, mode] = (scale, zero)
    dump(out / "calibration.csv", manifest)
    dump(out / "ranges.csv", ranges)

    def quantize(key):
        scale, zero = grids[key]

        def inject(layer, inputs, z):
            return ((z / scale).round().add_(zero).clamp_(0, 7).sub_(zero)).mul_(scale)

        return inject

    counts = Counter()
    paired = Counter()
    local = out / "predictions.csv"
    n = 0
    with local.open("w", encoding="utf-8", newline="") as stream:
        predictions = csv.writer(stream)
        predictions.writerow(["image", "target", "fp"] + [f"{s}_{b}_{m}" for s, b, m in grids])
        for x, target in batches(val):
            x = x.to(device, non_blocking=True)
            preds = [model(x).argmax(-1)]
            for key in grids:
                hook = model.blocks[key[1]].norm1.register_forward_hook(quantize(key))
                preds.append(model(x).argmax(-1))
                hook.remove()
            pred = torch.stack(preds, dim=1).cpu()
            hits = pred.eq(target[:, None])
            fp = hits[:, 0].int()
            for j in range(0, len(grids), 2):
                seed, block, _ = list(grids)[j]
                code = 4 * fp + 2 * hits[:, 1 + j].int() + hits[:, 2 + j].int()
                for mask, number in enumerate(code.bincount(minlength=8).tolist()):
                    paired[seed, block, mask] += number
            for offset, line in enumerate(pred.tolist()):
                predictions.writerow([val[n + offset].path, target[offset].item(), *line])
            n += len(x)
            counts["fp"] += fp.sum().item()
            if n % (args.batch * 25) == 0 or n == len(val):
                print(datestr(), n, counts["fp"], round(time.monotonic() - start, 2), flush=True)
                stream.flush()
    assert n == 50000
    dump(
        out / "paired.csv",
        [
            dict(seed=s, block=b, fp=(m >> 2), tensor=(m >> 1) & 1, channel=m & 1, images=v)
            for (s, b, m), v in paired.items()
        ],
    )
    rows = []
    for s in SEEDS:
        for b in BLOCKS:

            def score(bit):
                return sum(paired[s, b, m] for m in range(8) if m & bit)

            assert score(4) == counts["fp"]
            rows.append(
                dict(
                    seed=s,
                    block=b,
                    fp=score(4) / 500,
                    tensor=score(2) / 500,
                    channel=score(1) / 500,
                    delta_pp=(score(1) - score(2)) / 500,
                )
            )
    print(rows, flush=True)
    write_json(
        out / "summary.json",
        dict(
            end_utc=datestr(),
            validation=n,
            elapsed_seconds=round(time.monotonic() - start, 2),
            peak_allocated_MiB=round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
            if device.type == "cuda"
            else None,
            predictions_sha256=hash_file(local),
            top1_percent=rows,
        ),
    )
    dump(out / "accuracy.csv", rows)
    export_hits(local, out / "correctness.csv")


def export_hits(predictions, output):
    """Preserve the pairing of all 13 predictions without distributing labels."""
    with predictions.open(newline="") as stream:
        src = csv.reader(stream)
        headers = next(src)[2:]
        rows = [[int(p == target) for p in preds] for _, target, *preds in src]
    random.Random(3407).shuffle(rows)
    with output.open("w", newline="") as stream:
        dest = csv.writer(stream)
        dest.writerow(headers)
        dest.writerows(rows)
