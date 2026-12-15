"""Row-bounded references to portions of datasets."""

from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetRef


class DataSegment(DomainModel):
    """A non-empty, zero-based half-open row interval in a dataset revision."""

    segment_id: NonBlankText
    dataset: DatasetRef
    kind: Literal["cycle", "charge", "discharge", "rest", "pulse", "relaxation", "custom"]
    start_row: int = Field(ge=0, strict=True)
    stop_row_exclusive: int = Field(gt=0, strict=True)
    cycle_index: int | None = Field(default=None, ge=0, strict=True)
    step_index: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def _validate_row_interval(self) -> Self:
        if self.start_row >= self.stop_row_exclusive:
            raise ValueError("start_row must be less than stop_row_exclusive")
        if self.stop_row_exclusive > self.dataset.storage.row_count:
            raise ValueError("stop_row_exclusive must not exceed the dataset row_count")
        return self
