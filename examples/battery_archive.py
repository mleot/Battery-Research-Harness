"""Prepare one Battery Archive time series and inspect its first cycles."""

import argparse
from pathlib import Path

from battery.data.adapters.battery_archive import ArchiveExport, BatteryArchiveSource
from battery.tools.handlers import analyze_cycle_capacity
from battery.tools.schemas import CapacityRequest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    export = ArchiveExport.model_validate_json(args.export.read_bytes()) if args.export else None
    source = BatteryArchiveSource(args.cache, export=export)
    print(source.dataset.model_dump_json(indent=2))
    repo = source.prepare()
    dataset = repo.list_datasets()[0]
    print(dataset.storage.model_dump_json(indent=2))
    if source.dataset.protocol_family == "aging":
        request = CapacityRequest.model_validate(
            {
                "lens": "aging",
                # The public sample has nominal 60 s intervals up to 60.029 s here.
                "method": {"maximum_gap_s": 60.1} if export is None else {},
                "selection": {"cycle_range": {"minimum": 1, "maximum": 3}},
            }
        )
        result = analyze_cycle_capacity(request, repo=repo)
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
