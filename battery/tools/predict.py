"""Inspect the installed cell models or run a prediction from JSON."""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from battery.tools.cell import PredictionRequest, describe_predictor, predict_cell


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--describe", action="store_true", help="List modes, domain, limits and an example"
    )
    group.add_argument("--example", action="store_true", help="Print a runnable JSON request")
    group.add_argument(
        "--request", metavar="FILE", help="Read a JSON request from a file or - for stdin"
    )
    args = parser.parse_args()
    if args.request is None:
        card = describe_predictor()
        print(
            card.example.model_dump_json(exclude_unset=True)
            if args.example
            else card.model_dump_json(indent=2)
        )
        return 0
    try:
        payload = sys.stdin.read() if args.request == "-" else Path(args.request).read_bytes()
        req = PredictionRequest.model_validate_json(payload)
    except (OSError, ValidationError) as exc:
        parser.error(str(exc))
    result = predict_cell(req)
    print(result.model_dump_json())
    return int(result.prediction is None)


if __name__ == "__main__":
    raise SystemExit(main())
