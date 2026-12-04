"""One-command CPU selection replay and MSE plots."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .data import load
from .replay import MissingMC, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "statistics")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", help="Rule names in the snapshot manifest")
    parser.add_argument("--level", choices=("checkpoint", "batch"), default="checkpoint")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--distribution", choices=("normal", "student_t"))
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--floor", type=float, help="Completion-scale constant for the floored rule")
    parser.add_argument("--prompt-floor", type=float, help="Prompt-scale constant for the floored rule")
    parser.add_argument("--reference", choices=("best", "fixed"), default="best")
    parser.add_argument("--absolute", action="store_true", help="Plot MSE in archived units")
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()
    manifest, estimates, mc = load(args.data)
    rules = copy.deepcopy(manifest["rules"])
    for rule in rules.values():
        if rule["method"] == "pessimistic":
            if args.confidence is not None:
                rule["confidence"] = args.confidence
            if args.distribution is not None:
                rule["distribution"] = args.distribution
            if args.no_clip:
                rule["clip"] = False
                rule["label"] = rule["label"].replace("Clipped pessimistic", "Pessimistic")
    if args.floor is not None or args.prompt_floor is not None:
        if "pessimistic_floor" not in rules:
            parser.error("The snapshot has no pessimistic_floor rule")
        if args.floor is not None:
            rules["pessimistic_floor"]["floor_a"] = args.floor
        if args.prompt_floor is not None:
            rules["pessimistic_floor"]["floor_b"] = args.prompt_floor
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        result, records = evaluate(manifest, estimates, mc, rules=rules, methods=args.methods,
                                   reference=args.reference)
    except MissingMC as exc:
        (args.out / "missing_mc.json").write_text(json.dumps(exc.records, indent=2) + "\n")
        parser.exit(2, f"{exc}. See {args.out / 'missing_mc.json'}; no estimates were interpolated.\n")
    if not args.skip_plot:
        from .plot import render
        result["plot"] = dict(level=args.level, absolute=args.absolute,
                              axis_limits=render(result, records, args.out / "mse", level=args.level,
                                                 absolute=args.absolute, plot_settings=manifest.get("plot")))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.out / "selections.npz", **records)
    print(f"{result['retained']} estimation batches; {result['excluded']} all-zero batches excluded; "
          f"{len(result['cells'])} checkpoint/cells. Results: {args.out}")


if __name__ == "__main__":
    main()
