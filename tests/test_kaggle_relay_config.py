"""Unit tests for Kaggle TPU v5e-8 relay manifest and metadata validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.kaggle_tpu_relay.relay_config import (
    RelayManifest,
    compute_file_sha256,
    read_relay_manifest,
    remaining_steps_for_session,
    validate_kernel_metadata,
    verify_relay_checkpoint,
    write_relay_manifest,
)


def test_manifest_roundtrip_and_checksum_verification(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "step_000200.bin"
    checkpoint_path.write_bytes(b"hirpa-weights-v1")
    digest = compute_file_sha256(checkpoint_path)
    manifest_path = tmp_path / "relay_manifest.json"
    manifest = RelayManifest(
        run_id="scale125m_s42",
        preset="125M_bal_16l",
        step=200,
        target_steps=1000,
        seed=42,
        checkpoint_filename=checkpoint_path.name,
        checkpoint_sha256=digest,
        last_eval_summary={"pw_nb_acc": 0.55},
    )
    write_relay_manifest(manifest_path, manifest)
    loaded = read_relay_manifest(manifest_path)
    assert loaded == manifest
    assert verify_relay_checkpoint(tmp_path, manifest) == checkpoint_path

    checkpoint_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_relay_checkpoint(tmp_path, manifest)


def test_read_missing_manifest_returns_none(tmp_path: Path) -> None:
    assert read_relay_manifest(tmp_path / "missing.json") is None


def test_remaining_steps_caps_and_completes() -> None:
    assert remaining_steps_for_session(0, 1000, 300) == (0, 300)
    assert remaining_steps_for_session(850, 1000, 300) == (850, 1000)
    assert remaining_steps_for_session(1000, 1000, 300) == (1000, 1000)


def test_metadata_template_is_valid_tpu_v5e8() -> None:
    template_path = Path("scripts/kaggle_tpu_relay/kernel-metadata.json.template")
    metadata = json.loads(template_path.read_text(encoding="utf-8"))
    validate_kernel_metadata(metadata)
    assert metadata["is_private"] is True
