"""Checkpoint manifest and session-relay helpers for Kaggle TPU v5e-8."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

REQUIRED_METADATA_KEYS = (
    "id",
    "title",
    "code_file",
    "language",
    "kernel_type",
    "is_private",
    "enable_tpu",
    "machine_shape",
)


@dataclass(frozen=True)
class RelayManifest:
    run_id: str
    preset: str
    step: int
    target_steps: int
    seed: int
    checkpoint_filename: str
    checkpoint_sha256: str
    last_eval_summary: dict[str, float]


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_relay_manifest(manifest_path: Path, manifest: RelayManifest) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)


def read_relay_manifest(manifest_path: Path) -> RelayManifest | None:
    if not manifest_path.exists():
        return None
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return RelayManifest(
        run_id=str(raw["run_id"]),
        preset=str(raw["preset"]),
        step=int(raw["step"]),
        target_steps=int(raw["target_steps"]),
        seed=int(raw["seed"]),
        checkpoint_filename=str(raw["checkpoint_filename"]),
        checkpoint_sha256=str(raw["checkpoint_sha256"]),
        last_eval_summary={str(k): float(v) for k, v in dict(raw["last_eval_summary"]).items()},
    )


def verify_relay_checkpoint(checkpoint_dir: Path, manifest: RelayManifest) -> Path:
    checkpoint_path = checkpoint_dir / manifest.checkpoint_filename
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Relay checkpoint missing: {checkpoint_path}")
    actual_sha256 = compute_file_sha256(checkpoint_path)
    if actual_sha256 != manifest.checkpoint_sha256:
        raise ValueError(
            f"Relay checkpoint checksum mismatch for {checkpoint_path.name}: "
            f"expected {manifest.checkpoint_sha256}, got {actual_sha256}"
        )
    return checkpoint_path


def remaining_steps_for_session(
    current_step: int,
    target_steps: int,
    max_session_steps: int,
) -> tuple[int, int]:
    if current_step >= target_steps:
        return current_step, current_step
    end_step = min(target_steps, current_step + max(1, max_session_steps))
    return current_step, end_step


def validate_kernel_metadata(metadata: dict[str, object]) -> None:
    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ValueError(f"Missing required Kaggle metadata keys: {missing}")
    if metadata["enable_tpu"] is not True:
        raise ValueError("Expected enable_tpu=True for TPU v5e-8 relay")
    if metadata["machine_shape"] != "TpuV5E8":
        raise ValueError(
            f"Expected machine_shape='TpuV5E8', got {metadata['machine_shape']!r}"
        )
