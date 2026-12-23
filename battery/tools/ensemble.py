"""Decode portable numerical weights at the host boundary."""

import json
from hashlib import sha256
from importlib.resources import files
from io import BytesIO

import numpy as np

from battery.domain.base import DomainModel
from battery.ml.adaptive import Calibration, Learned, Transport
from battery.ml.spme_dynamics import SaltNetwork
from battery.simulation.neural import Network


def decode(data: bytes, mode: Learned, train_sha256: str) -> tuple[Network, ...]:
    if mode == "solid":
        mode = "coupled"
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        info = json.loads(str(archive["metadata"]))
        if (
            info["version"] != "1.0"
            or info["seeds"] != [83, 97, 109]
            or info["train"] != train_sha256
        ):
            raise ValueError("unexpected ensemble metadata")
        return tuple(
            Network(*(archive[f"{mode}.{seed}.{k}"] for k in "wbvcud")) for seed in info["seeds"]
        )


MANIFEST_SHA256 = "43926d6b2edc063852af7ab831c0ac795903d9e4dfaae85e863c32cac34c1e04"


class Manifest(DomainModel):
    weights_sha256: str
    train_sha256: str
    calibration: dict[Learned, Calibration]


def load_ensemble(mode: Learned) -> tuple[Manifest, tuple[Network, ...]]:
    root = files("battery.tools")
    meta = root.joinpath("conditions.json").read_bytes()
    if sha256(meta).hexdigest() != MANIFEST_SHA256:
        raise ValueError("calibration manifest mismatch")
    manifest = Manifest.model_validate_json(meta)
    data = root.joinpath("conditions.npz").read_bytes()
    if sha256(data).hexdigest() != manifest.weights_sha256:
        raise ValueError("ensemble digest mismatch")
    return manifest, decode(data, mode, manifest.train_sha256)


TRANSPORT_SHA256 = "aacfaf013f7e590d90d208289cb402e463bba1e1bf3e0d14bf80837bddc750d9"


def load_transport(mode: Transport) -> tuple[tuple[SaltNetwork, ...], Calibration, str]:
    data = files("battery.tools").joinpath("transport.npz").read_bytes()
    if sha256(data).hexdigest() != TRANSPORT_SHA256:
        raise ValueError("unexpected SPMe transport ensemble")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        gates = json.loads(str(archive["calibration"]))
        members = tuple(
            SaltNetwork(w, u)
            for w, u in zip(archive[f"{mode}.branch"], archive[f"{mode}.trunk"], strict=True)
        )
        return members, Calibration.model_validate(gates[mode]), TRANSPORT_SHA256
