"""Normalize the pinned BDA Faraday release and prepare it in a verified local cache."""

from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

import polars as pl

from battery.data.adapters.bdf import scan_bdf_cycling
from battery.data.adapters.verified import VerifiedCyclingSource
from battery.data.validation import CURRENT_COLUMN
from battery.domain.dataset import (
    DatasetUpstream,
    RemoteDatasetRef,
)
from battery.domain.protocol import Protocol

RELEASE_DOI = "10.5281/zenodo.22230066"
RECORD_URL = "https://zenodo.org/records/22230066"
FARADAY_RATE_SHA256 = "1c89d3d71da8359e7789cc274ff1874cc4a691c9212051a26e321721d0941d8f"
FARADAY_RAW_SHA256 = "650e7f9ac5217b4db158047e50b6b464100b13f4859002421114edebca629b35"
FARADAY_RATE_FILENAME = "faraday__lg-INR21700M50-2019-002__2019-06-02__rate__25degC__maccor.bdf.csv"
FARADAY_RATE_RECIPE = "Rate-capability cycling on an LG INR21700-M50 cell at 25 °C."
_FARADAY_DISCHARGE_STEPS = (2, 7, 12, 17, 22)
_FARADAY_ROW_COUNT = 6313
_MAX_DOWNLOAD_BYTES = 1024 * 1024
_FARADAY_NORMALIZATION = (
    f"Restored negative discharge current for steps {_FARADAY_DISCHARGE_STEPS} "
    f"using raw Maccor Md in Zenodo 18986774, SHA-256 {FARADAY_RAW_SHA256}. "
    "Presence of the exact BDF release digest is required for this correction."
)


def faraday_upstream(content_sha256: str) -> DatasetUpstream:
    """Describe the source bytes used for Faraday revision 2."""
    return DatasetUpstream(
        url=f"{RECORD_URL}/files/{FARADAY_RATE_FILENAME}?download=1",
        release_doi=RELEASE_DOI,
        format="bdf_csv",
        content_sha256=content_sha256,
        normalization=_FARADAY_NORMALIZATION,
    )


def normalize_faraday_current(frame: pl.DataFrame) -> pl.DataFrame:
    """Restore polarity after the caller verifies the exact Faraday source digest."""
    # Raw Maccor Md identifies these unsigned BDF currents as discharge.
    return frame.with_columns(
        pl.when(pl.col("step_count").is_in(_FARADAY_DISCHARGE_STEPS))
        .then(-pl.col(CURRENT_COLUMN))
        .otherwise(pl.col(CURRENT_COLUMN))
        .alias(CURRENT_COLUMN)
    )


def _download(url: str, file: Path) -> None:
    # The caller owns the pinned provider URL, and limits the maximum response size.
    with urlopen(url, timeout=30) as response, file.open("wb") as stream:
        payload = response.read(_MAX_DOWNLOAD_BYTES + 1)
        if len(payload) > _MAX_DOWNLOAD_BYTES:
            raise ValueError("BDA release file exceeds the download size limit")
        stream.write(payload)


class BdaFaradaySource(VerifiedCyclingSource):
    """One operator-enabled BDA release, with no network access during discovery."""

    def __init__(self, root: Path, *, download: Callable[[str, Path], None] = _download) -> None:
        dataset = RemoteDatasetRef(
            dataset_id="bda-faraday-rate",
            revision=2,
            modality="cycling",
            origin="experimental",
            protocol_family="rate_capability",
            protocol_id="bda-faraday-rate",
            protocol_revision=1,
            test_run_id="bda-faraday-rate-run",
            upstream=faraday_upstream(FARADAY_RATE_SHA256),
        )
        super().__init__(
            root / f"faraday-r2-{FARADAY_RATE_SHA256}",
            dataset=dataset,
            protocol=Protocol(
                protocol_id=dataset.protocol_id,
                revision=dataset.protocol_revision,
                name="Faraday Institution rate capability",
                family=dataset.protocol_family,
                target_temperature_c=25.0,
                procedure_ref=f"{RECORD_URL}/files/datasets.json?download=1",
                recipe_summary=FARADAY_RATE_RECIPE,
            ),
            filename=FARADAY_RATE_FILENAME,
            download=download,
            normalize=lambda raw: normalize_faraday_current(scan_bdf_cycling(raw).collect()),
            expected_rows=_FARADAY_ROW_COUNT,
        )
