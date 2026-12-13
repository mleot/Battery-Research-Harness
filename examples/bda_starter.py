"""Import measured Battery Data Alliance tests and their protocol recipes."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from urllib.parse import quote

import polars as pl

from battery.data.adapters.bdf import scan_bdf_cycling
from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import CURRENT_COLUMN, CYCLING_SCHEMA_VERSION, validate_cycling_data
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage
from battery.domain.protocol import Protocol, ProtocolFamily, TestRun

RELEASE_DOI = "10.5281/zenodo.22230066"
RECORD_URL = "https://zenodo.org/records/22230066"
FARADAY_RATE_SHA256 = "1c89d3d71da8359e7789cc274ff1874cc4a691c9212051a26e321721d0941d8f"
FARADAY_RAW_SHA256 = "650e7f9ac5217b4db158047e50b6b464100b13f4859002421114edebca629b35"
_FARADAY_DISCHARGE_STEPS = (2, 7, 12, 17, 22)


class _Source(NamedTuple):
    dataset_id: str
    family: ProtocolFamily
    filename: str
    recipe: str


_STARTER_SOURCES = (
    _Source(
        "bda-faraday-rate",
        "rate_capability",
        "faraday__lg-INR21700M50-2019-002__2019-06-02__rate__25degC__maccor.bdf.csv",
        "Rate-capability cycling on an LG INR21700-M50 cell at 25 °C.",
    ),
    _Source(
        "bda-fzj-hppc",
        "hppc",
        "FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv",
        "Hybrid pulse power characterization on an INR21700 cell at 25 °C.",
    ),
)
_ADDITIONAL_SOURCES = (
    _Source(
        "bda-dlr-ligr-gitt",
        "gitt",
        "DLR__LiGrHydra0b__20221114__GITT__25degC__Basytec.bdf.csv",
        "Galvanostatic intermittent titration of a Li-Gr cell at 25 °C.",
    ),
    _Source(
        "bda-dlr-ligr-pocv",
        "pocv",
        "DLR__LiGrHydra0b__20230131__POCV__25degC__Basytec.bdf.csv",
        "Pseudo-open-circuit voltage characterization of a Li-Gr cell at 25 °C.",
    ),
    _Source(
        "bda-dlr-lilnmo-pocv",
        "pocv",
        "DLR__LiLNMOHydra0b__20221125__POCV__25degC__Basytec.bdf.csv",
        "Pseudo-open-circuit voltage characterization of a Li-LNMO cell at 25 °C.",
    ),
    _Source(
        "bda-dlr-lilnmo-gitt",
        "gitt",
        "DLR__LiLNMOHydra0b__20221130__GITT__25degC__Basytec.bdf.csv",
        "Galvanostatic intermittent titration of a Li-LNMO cell at 25 °C.",
    ),
    _Source(
        "bda-sintef-c30",
        "slow_cycle",
        "SINTEF__G20M7-202512-Gru6mV__20251228__C30__25degC__Neware.bdf.csv",
        "C/30 slow cycling at 25 °C, per the release manifest.",
    ),
    _Source(
        "bda-sintef-coin-cycling",
        "custom",
        "SINTEF__LiGrR2032__2024-04-30__25degC__Landt.bdf.csv",
        "Li-Gr coin-cell cycling at 25 °C. The source gives no detailed recipe.",
    ),
    _Source(
        "bda-sintef-sodium-gitt",
        "gitt",
        "SINTEF__NaCR32140-MP10-04__2025-08-25__GITT_0p05C_25degC__BioLogic.bdf.csv",
        "C/20 galvanostatic intermittent titration of a sodium-ion cell at 25 °C.",
    ),
    _Source(
        "bda-sintef-dcir",
        "dcir",
        "SINTEF__SLPBA842124HV-06__20241011__DCIR__0p1C__25degC__Novonix.bdf.parquet",
        "0.1C direct-current internal resistance characterization at 25 °C.",
    ),
    _Source(
        "bda-shandong-pulse",
        "pulse",
        "shandong__nacr32140-mp10__2023-10-10__pulse__25degC__arbin.bdf.csv",
        "Pulse testing of a sodium-ion cell at 25 °C.",
    ),
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_bda_starter(
    release: Path, destination: Path, *, include_full_release: bool = False
) -> ParquetCatalog:
    """Write a local catalog for the starter files or the complete published release."""
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((release / "datasets.json").read_text(encoding="utf-8"))
    if manifest["artifact_record"]["doi"] != RELEASE_DOI:
        raise ValueError(f"expected Battery Data Alliance release {RELEASE_DOI}")
    published = {entry["bdf_file"]: entry for entry in manifest["datasets"]}
    sources_to_import = _STARTER_SOURCES
    if include_full_release:
        sources_to_import += _ADDITIONAL_SOURCES
        downloaded = {
            p.name for p in release.iterdir() if p.name.endswith((".bdf.csv", ".bdf.parquet"))
        }
        if {source.filename for source in sources_to_import} != downloaded:
            raise ValueError("local BDF files do not match the complete classified release")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bda-starter-", dir=destination.parent) as directory:
        root = Path(directory) / "repository"
        root.mkdir()
        protocols, test_runs, datasets, provenance = [], [], [], []
        for dataset_id, family, filename, recipe in sources_to_import:
            record = published[filename]
            source = release / filename
            source_digest = _sha256(source)
            if source_digest != record["bdf_sha256"]:
                raise ValueError(f"SHA-256 mismatch for {filename}")
            frame = scan_bdf_cycling(source).collect()
            revision = 1
            normalization = "Stored as Parquet with canonical cycling dtypes."
            if dataset_id == "bda-faraday-rate" and source_digest == FARADAY_RATE_SHA256:
                # The raw Maccor Md column identifies which unsigned BDF currents are discharge.
                frame = frame.with_columns(
                    pl.when(pl.col("step_count").is_in(_FARADAY_DISCHARGE_STEPS))
                    .then(-pl.col(CURRENT_COLUMN))
                    .otherwise(pl.col(CURRENT_COLUMN))
                    .alias(CURRENT_COLUMN)
                )
                revision = 2
                normalization = (
                    f"Restored negative discharge current for steps {_FARADAY_DISCHARGE_STEPS} "
                    f"using raw Maccor Md in Zenodo 18986774, SHA-256 {FARADAY_RAW_SHA256}. "
                    "Presence of the exact BDF release digest is required for this correction."
                )
            row_count = validate_cycling_data(frame.lazy())
            if row_count != record["rows"]:
                raise ValueError(f"published row count does not match {filename}")

            source_url = f"{RECORD_URL}/files/{quote(filename)}?download=1"
            protocol = Protocol(
                protocol_id=dataset_id,
                revision=1,
                name=f"{record['provider']} {family.replace('_', ' ')}",
                family=family,
                target_temperature_c=25.0,
                procedure_ref=f"{RECORD_URL}/files/datasets.json?download=1",
                recipe_summary=recipe,
            )
            protocols.append(protocol)
            run = TestRun(
                run_id=f"{dataset_id}-run",
                protocol_id=protocol.protocol_id,
                protocol_revision=protocol.revision,
                status="unknown",
            )
            test_runs.append(run)
            parquet = root / family / f"{dataset_id}.parquet"
            parquet.parent.mkdir(exist_ok=True)
            frame.write_parquet(parquet, compression="zstd")
            dataset = DatasetRef(
                dataset_id=dataset_id,
                revision=revision,
                modality="cycling",
                origin="experimental",
                source=DatasetSource(
                    test_run_id=run.run_id,
                    protocol_id=protocol.protocol_id,
                    protocol_revision=protocol.revision,
                ),
                storage=DatasetStorage(
                    uri=parquet.relative_to(root).as_posix(),
                    content_sha256=_sha256(parquet),
                    schema_version=CYCLING_SCHEMA_VERSION,
                    row_count=row_count,
                ),
            )
            datasets.append(dataset)
            provenance.append(
                {
                    "dataset_id": dataset_id,
                    "dataset_revision": dataset.revision,
                    "test_run_id": run.run_id,
                    "protocol_id": protocol.protocol_id,
                    "provider": record["provider"],
                    "source_filename": filename,
                    "source_url": source_url,
                    "source_sha256": source_digest,
                    "source_notes": record["notes"],
                    "output_sha256": dataset.storage.content_sha256,
                    "normalization": normalization,
                }
            )

        catalog = ParquetCatalog(
            protocols=tuple(protocols), test_runs=tuple(test_runs), datasets=tuple(datasets)
        )
        (root / "catalog.json").write_text(
            catalog.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        sources = {
            "release_doi": RELEASE_DOI,
            "license": manifest["license"],
            "datasets": provenance,
        }
        (root / "sources.json").write_text(
            json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        repository = LocalParquetRepository(root)
        for dataset in repository.list_datasets():
            repository.verify_dataset(dataset)
        destination.mkdir()
        root.rename(destination)
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Directory containing the published BDF files")
    parser.add_argument(
        "destination", type=Path, help="New directory for the local Parquet repository"
    )
    parser.add_argument("--all", action="store_true", help="Import all 11 published BDF files")
    args = parser.parse_args()
    catalog = write_bda_starter(args.release, args.destination, include_full_release=args.all)
    for dataset in catalog.datasets:
        print(
            f"{dataset.dataset_id} revision {dataset.revision}: {dataset.storage.row_count:,} rows"
        )


if __name__ == "__main__":
    main()
