"""ViT PTQ experiments and verification of the submitted tables."""

import argparse

from src.paths import configure_caches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="Recalculate reported comparisons without PyTorch")
    check.add_argument(
        "--rerun", help="Compare a new LayerNorm output folder with the submitted measurements"
    )
    commands.add_parser("list", help="Print available configurations")
    for name in ("layernorm", "run", "smoke"):
        p = commands.add_parser(name)
        if name != "layernorm":
            p.add_argument("profiles", nargs="+")
            p.add_argument("--seed", type=int, default=3407)
            p.add_argument("--steps", type=int, default=None)
            p.add_argument(
                "--large-threshold",
                type=float,
                help="Assumed probability threshold for the Large diagnostic",
            )
        if name != "smoke":
            p.add_argument("--data-root", default="data/imagenet")
        p.add_argument("--output", default="runs/" + name)
        p.add_argument("--device", default="cpu" if name == "smoke" else "cuda:0")
        p.add_argument("--batch", type=int, default={"run": 32, "smoke": 4, "layernorm": 128}[name])
        p.add_argument("--workers", type=int, default=6 if name == "layernorm" else 0)
    args = parser.parse_args()
    if args.action == "check":
        from src.validation import verify

        return verify(args.rerun)
    if args.action == "list":
        from src.profiles import PROFILES

        for name, profile in PROFILES.items():
            print(name, profile.family, profile.model, profile.precision)
        return
    configure_caches()
    if args.action == "layernorm":
        from src.layernorm import run
    else:
        from src.evaluation import run
    run(args)


if __name__ == "__main__":
    main()
