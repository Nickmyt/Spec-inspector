"""Entry point.

    python -m spec_inspector            open the UI
    python -m spec_inspector --cli      print the full report in the terminal
    python -m spec_inspector --json     print detected specs as JSON
"""

import argparse
import json
import sys

from .detect import detect
from .guides import build_report
from .recommend import USE_CASES, load_catalog, recommend


def main() -> None:
    p = argparse.ArgumentParser(prog="spec_inspector", description="Recommend local AI models for this computer.")
    p.add_argument("--cli", action="store_true", help="print the report instead of opening the UI")
    p.add_argument("--json", action="store_true", help="print detected specs as JSON")
    p.add_argument("--use-case", choices=USE_CASES, default="general")
    p.add_argument("--ctx", type=int, default=8192, help="context length to plan for (default 8192)")
    p.add_argument("--catalog", help="path to a custom catalog.json")
    p.add_argument("-o", "--output", help="also save the report to this file")
    args = p.parse_args()

    if not (args.cli or args.json or args.output):
        try:
            from .ui import run
        except ImportError:
            print("Tkinter isn't available, so showing the text report instead.\n"
                  "(On Linux install it with e.g. `sudo apt install python3-tk`.)\n", file=sys.stderr)
        else:
            run()
            return

    specs = detect()
    if args.json:
        print(json.dumps(specs.to_dict(), indent=2))
        return
    recs = recommend(specs, args.use_case, args.ctx, load_catalog(args.catalog))
    report = build_report(specs, recs, args.use_case, args.ctx)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Saved {args.output}", file=sys.stderr)
    if args.cli or not args.output:
        print(report)


if __name__ == "__main__":
    main()
