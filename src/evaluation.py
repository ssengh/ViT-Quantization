"""Execute profiles with shared input manifests and independent output folders."""

from .dataset import create_fixture
from .experiment import ExperimentSuite
from .paths import project_path, write_json
from .profiles import PROFILES


def run(args):
    smoke = args.action == "smoke"
    for key in args.profiles:
        if key not in PROFILES:
            raise ValueError(f"Unknown profile {key}. See main.py list.")
        if PROFILES[key].intervention == "restore-l-region":
            if not args.large_threshold or not 0 < args.large_threshold <= 1:
                raise ValueError(
                    "Large is unspecified. Set --large-threshold in (0,1] for a sensitivity test."
                )
    if args.batch < 1 or args.workers < 0 or (args.steps is not None and args.steps < 1):
        raise ValueError("Check batch, workers and steps")
    base = project_path(args.output)
    if base.is_relative_to(project_path("results")):
        raise ValueError("Choose a working directory outside results/")
    data = create_fixture(base / "fixture") if smoke else args.data_root
    steps = args.steps if args.steps is not None else (2 if smoke else None)
    root = base / f"seed-{args.seed}"
    suite = ExperimentSuite(
        data,
        root,
        device=args.device,
        workers=args.workers,
        batch_size=args.batch,
        steps=steps,
        smoke=smoke,
        seed=args.seed,
        large_threshold=args.large_threshold,
        max_blocks=2 if smoke else None,
    )
    print("Synthetic inputs · functional check only" if smoke else "ImageNet-1K")
    summary = {}
    for key in args.profiles:
        result = suite.run(key)
        if smoke:
            summary[key] = "passed"
        else:
            summary[key] = {
                m: result[m]
                for m in ("top1", "top5", "examples", "elapsed_seconds", "gate", "delta_pp")
                if m in result
            }
        print(key, summary[key], flush=True)
    write_json(root / "summary.json", {"smoke": smoke, "selected": summary})
