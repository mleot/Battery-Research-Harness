"""Inspect the installed cell models or run a prediction from JSON."""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from battery.tools.cell import (
    TRANSPORT_EXAMPLE,
    CalibrationRequest,
    PredictionRequest,
    RadiusRequest,
    ReplayRequest,
    calibrate_cell,
    calibrated_example,
    calibration_example,
    describe_predictor,
    fit_particle_radii,
    predict_cell,
    replay_cell,
)
from battery.tools.measured import EXAMPLE as MEASURED_EXAMPLE
from battery.tools.measured import MeasuredRequest, predict_measured
from battery.tools.particle import EXAMPLE as PARTICLE_EXAMPLE
from battery.tools.particle import ParticleRequest, predict_particle
from battery.tools.transport_confidence import EXAMPLE as CONFIDENCE_EXAMPLE
from battery.tools.transport_confidence import ConfidenceRequest, predict_confident
from battery.tools.transport_stream import EXAMPLE as STREAM_EXAMPLE
from battery.tools.transport_stream import StreamRequest, advance_cell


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
    group.add_argument(
        "--replay", metavar="FILE", help="Compare timed observations, or - for stdin"
    )
    group.add_argument(
        "--fit-radii", metavar="FILE", help="Fit radii from grid voltages, or - for stdin"
    )
    group.add_argument(
        "--calibrate",
        metavar="FILE",
        help="Fit a curve from two full LG M50 discharges, or - for stdin",
    )
    group.add_argument(
        "--calibration-example",
        action="store_true",
        help="Print synthetic discharge inputs for --calibrate (negative A, seconds, volts)",
    )
    group.add_argument(
        "--calibrated-example",
        action="store_true",
        help="Print a runnable measured SPMe prediction request",
    )
    group.add_argument(
        "--particle",
        metavar="FILE",
        help="Predict anode concentration from a 600 s recipe or - for stdin",
    )
    group.add_argument(
        "--particle-example", action="store_true", help="Print a runnable anode diffusion request"
    )
    group.add_argument(
        "--transport-example",
        action="store_true",
        help="Print a nonlinear SPMe voltage request with current reversal",
    )
    group.add_argument(
        "--stream-example", action="store_true", help="Print a resumable SPMe request"
    )
    group.add_argument(
        "--stream", metavar="FILE", help="Advance a research SPMe packet, or - for stdin"
    )
    group.add_argument(
        "--confident-example",
        action="store_true",
        help="Print a guarded electrolyte transport request",
    )
    group.add_argument(
        "--confident",
        metavar="FILE",
        help="Use validation-selected transport with a voltage guard, or - for stdin",
    )
    group.add_argument(
        "--measured-example", action="store_true", help="Print a rested LG M50 discharge request"
    )
    group.add_argument(
        "--measured", metavar="FILE", help="Predict LG M50 discharge voltage, or - for stdin"
    )
    args = parser.parse_args()
    if args.confident_example:
        print(CONFIDENCE_EXAMPLE.model_dump_json(exclude_unset=True))
        return 0
    if args.measured_example:
        print(MEASURED_EXAMPLE.model_dump_json(exclude_unset=True))
        return 0
    if args.stream_example:
        print(STREAM_EXAMPLE.model_dump_json(exclude_unset=True))
        return 0
    if args.transport_example:
        print(TRANSPORT_EXAMPLE.model_dump_json(exclude_unset=True))
        return 0
    if args.particle_example:
        print(PARTICLE_EXAMPLE.model_dump_json(exclude_unset=True))
        return 0
    if args.calibration_example:
        print(calibration_example().model_dump_json(exclude_unset=True))
        return 0
    if args.calibrated_example:
        print(calibrated_example().model_dump_json(exclude_unset=True))
        return 0
    source = (
        args.confident
        or args.measured
        or args.stream
        or args.particle
        or args.request
        or args.replay
        or args.fit_radii
        or args.calibrate
    )
    if source is None:
        card = describe_predictor()
        print(
            card.example.model_dump_json(exclude_unset=True)
            if args.example
            else card.model_dump_json(indent=2)
        )
        return 0
    try:
        payload = sys.stdin.read() if source == "-" else Path(source).read_bytes()
        if args.confident:
            result = predict_confident(ConfidenceRequest.model_validate_json(payload))
        elif args.measured:
            result = predict_measured(MeasuredRequest.model_validate_json(payload))
        elif args.stream:
            result = advance_cell(StreamRequest.model_validate_json(payload))
        elif args.particle:
            result = predict_particle(ParticleRequest.model_validate_json(payload))
        elif args.calibrate:
            result = calibrate_cell(CalibrationRequest.model_validate_json(payload))
        elif args.fit_radii:
            result = fit_particle_radii(RadiusRequest.model_validate_json(payload))
        elif args.replay:
            result = replay_cell(ReplayRequest.model_validate_json(payload))
        else:
            result = predict_cell(PredictionRequest.model_validate_json(payload))
    except (OSError, ValidationError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json())
    return int(result.status == "not_applicable")


if __name__ == "__main__":
    raise SystemExit(main())
