"""Prepare canonical cycling data for a simulation, before backend sign conversion."""

import polars as pl

from battery.data.validation import validate_cycling_data
from battery.domain.protocol import ProtocolProgram


def replay_program(rows: pl.DataFrame, *, protocol_id: str, revision: int) -> ProtocolProgram:
    """Rebase a verified segment to t=0. Ambiguous duplicate timestamps are rejected."""
    validate_cycling_data(rows.lazy())
    if rows.is_empty():
        raise ValueError("empty replay")
    time = rows["test_time_second"]
    return ProtocolProgram(
        protocol_id=protocol_id,
        revision=revision,
        time_s=tuple(time - time[0]),
        current_a=tuple(rows["current_ampere"]),
    )
