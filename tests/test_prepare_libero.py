"""Exercise offline validation without downloading the training set."""

import hashlib
import json

import pytest

from scripts import prepare_libero


def test_verified_snapshot_and_corruption(tmp_path, monkeypatch):
    manifest = tmp_path / "checksums"
    shard = tmp_path / "file.parquet"
    shard.write_bytes(b"sample")
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest.write_text(f"{digest}  {shard.name}\n")
    monkeypatch.setattr(prepare_libero, "MANIFEST", manifest)
    prepare_libero.prepare(tmp_path, download=False)
    marker = tmp_path / "validation.json"
    assert json.loads(marker.read_text())["revision"] == prepare_libero.REVISION

    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_libero.prepare(tmp_path, download=False)
    assert not marker.exists()


def test_manifest_covers_the_release():
    entries = prepare_libero.MANIFEST.read_text().splitlines()
    files = {line.split("  ")[1] for line in entries}
    assert len(files) == 349
    assert len([name for name in files if name.startswith("data/")]) == 345
    assert {"meta/info.json", "meta/stats.json"} <= files
