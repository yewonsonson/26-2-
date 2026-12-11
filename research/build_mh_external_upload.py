"""Build a hash-manifested upload archive for the MH compatibility probe."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


BASE = Path(__file__).resolve().parent
PACKAGE = BASE / "mh_external_20261125"
ARCHIVE = BASE / "mh_external_main_upload_20261125.zip"
FILES = [
    "README.md",
    "check_mh_cpu.py",
    "common_validation_provenance.json",
    "common_validation_runtime.json",
    "dataset_spec.json",
    "evaluate_mh_main.py",
    "expected_environment_metadata.json",
    "model_registry.json",
    "prepare_and_probe_mh.py",
    "run_mh_external.sh",
    "run_mh_main.sh",
    "smoke_mh_main.py",
    "sensitivity_helpers.py",
    "shared_validation.py",
    "source/lift_mh_raw_v15.hdf5",
    "verify_package.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    files = {}
    for name in FILES:
        path = (PACKAGE / name).resolve()
        assert path.is_relative_to(PACKAGE.resolve()), name
        assert path.is_file(), f"Missing package file: {name}"
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    manifest = {
        "package": "mh_external_compatibility_probe",
        "created_from": str(PACKAGE),
        "files": files,
    }
    manifest_path = PACKAGE / "package_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(manifest_path, "mh_external_20261125/package_manifest.json")
        for name in FILES:
            z.write(PACKAGE / name, f"mh_external_20261125/{name}")
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert "mh_external_20261125/source/lift_mh_raw_v15.hdf5" in z.namelist()
    print(f"ARCHIVE: {ARCHIVE}")
    print(f"BYTES: {ARCHIVE.stat().st_size}")
    print(f"SHA256: {sha256(ARCHIVE)}")


if __name__ == "__main__":
    main()
