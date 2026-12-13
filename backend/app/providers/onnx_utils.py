"""Shared ONNX Runtime provider selection and SHA-256 checkpoint verification helpers."""

import hashlib
import hmac
from pathlib import Path


def resolve_ort_execution_providers(
    requested_device: str, available_providers: list[str]
) -> tuple[list[str], str]:
    """Select ONNX Runtime execution providers matching COMPUTE_DEVICE."""
    req = requested_device.lower().strip()
    if req == "cuda" and "CUDAExecutionProvider" in available_providers:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"
    if req in {"mps", "coreml"} and "CoreMLExecutionProvider" in available_providers:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "coreml"
    if req == "auto":
        if "CUDAExecutionProvider" in available_providers:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"
        if "CoreMLExecutionProvider" in available_providers:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "coreml"
    return ["CPUExecutionProvider"], "cpu"


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a model file using streamed reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_file_sha256(path: Path, expected_sha256: str = "") -> str:
    """Compute file SHA-256 and raise ValueError if expected_sha256 does not match."""
    actual = compute_file_sha256(path)
    cleaned = expected_sha256.strip().lower()
    if cleaned and not hmac.compare_digest(actual, cleaned):
        raise ValueError(
            f"SHA-256 checksum mismatch for '{path.name}': expected {cleaned}, got {actual}."
        )
    return actual
