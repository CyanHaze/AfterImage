"""Download and verify the annotated LIBERO snapshot used by AfterImage."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from tqdm import tqdm

REPOSITORY = "ybwowen/libero"
REVISION = "477f79595e4bc55829706fc655419523ae1da3b9"
MANIFEST = Path(__file__).with_name("libero.sha256")


def prepare(root: Path, *, download: bool):
    """Match all training shards and metadata against the audited release."""
    entries = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split("  ", 1)
        entries[name] = digest

    marker = root / "validation.json"
    # An interrupted verification must not leave a previous success marker.
    marker.unlink(missing_ok=True)
    if download:
        snapshot_download(
            REPOSITORY,
            repo_type="dataset",
            revision=REVISION,
            local_dir=root,
            allow_patterns=list(entries),
        )

    shards = {str(p.relative_to(root)) for p in root.rglob("*.parquet")}
    expected = {name for name in entries if name.endswith(".parquet")}
    if shards != expected:
        raise ValueError(f"Unexpected or missing Parquet shards: {sorted(shards ^ expected)}")
    for name, digest in tqdm(entries.items(), desc="Verifying LIBERO"):
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")

    report = {
        "schema": "guidedvla-libero-validation-v1",
        "status": "PASS",
        "repository": REPOSITORY,
        "revision": REVISION,
        "all_lfs_sha256_verified": True,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    }
    marker.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Verified {len(entries)} files. Wrote {marker}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check an existing local copy without downloading.")
    args = parser.parse_args()
    prepare(Path(os.environ.get("AFTERIMAGE_DATA", "data/libero")).expanduser(), download=not args.verify_only)
