"""Interpolate paired relaxed electrode potential branches on common support."""

from typing import Literal

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning


class OCPSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    electrode: Literal["negative", "positive"]
    temperature_c: float = Field(gt=-273.15)
    reference: Literal["Li/Li+"] = "Li/Li+"
    maximum_stoichiometry_gap: float = Field(gt=0, le=1)


class OCPCurveResult(DomainModel):
    conditions: OCPSpec
    stoichiometry: tuple[float, ...] = ()
    midpoint_v: tuple[float, ...] = ()
    delithiation_minus_lithiation_v: tuple[float, ...] = ()
    diagnostics: tuple[AnalysisWarning, ...] = ()


def pair_ocp(
    lithiation_x: np.ndarray,
    lithiation_v: np.ndarray,
    delithiation_x: np.ndarray,
    delithiation_v: np.ndarray,
    spec: OCPSpec,
) -> OCPCurveResult:
    """Use relaxed half-cell samples at the same temperature and reference, never extrapolate."""

    def reject(message: str) -> OCPCurveResult:
        return OCPCurveResult(
            conditions=spec,
            diagnostics=(
                AnalysisWarning(code="unsupported_ocp_branches", severity="error", message=message),
            ),
        )

    branches = []
    for x, v in ((lithiation_x, lithiation_v), (delithiation_x, delithiation_v)):
        x, v = np.asarray(x, dtype=float), np.asarray(v, dtype=float)
        if (
            x.ndim != 1
            or x.shape != v.shape
            or len(x) < 2
            or not np.isfinite([x, v]).all()
            or x.min() < 0
            or x.max() > 1
        ):
            return reject("Expected aligned finite potentials and stoichiometry in [0,1]")
        if x[0] > x[-1]:
            x, v = x[::-1], v[::-1]
        if np.any(np.diff(x) <= 0) or np.any(np.diff(x) > spec.maximum_stoichiometry_gap):
            return reject("Require monotone branches with no oversized interpolation gap")
        branches.append((x, v))
    (a, u), (b, w) = branches
    grid = np.union1d(a, b)
    grid = grid[(grid >= max(a[0], b[0])) & (grid <= min(a[-1], b[-1]))]
    if len(grid) < 2:
        return reject("Branches lack a common interval")
    left, right = np.interp(grid, a, u), np.interp(grid, b, w)
    return OCPCurveResult(
        conditions=spec,
        stoichiometry=grid,
        midpoint_v=(left + right) / 2,
        delithiation_minus_lithiation_v=right - left,
    )
