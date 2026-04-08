#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "Tests" / "ML-KEMTests" / "Fixtures" / "python_vectors.json"
SWIFT_SCRATCH_PATH = Path(os.environ.get("MLKEM_SWIFT_SCRATCH_PATH", REPO_ROOT / ".swift-cross-build"))
sys.path.insert(0, str(REPO_ROOT / "python"))

from mlkem_reference import MLKEM  # noqa: E402


def deterministic_bytes(tag: int) -> bytes:
    return bytes(((tag + offset) & 0xFF) for offset in range(32))


def build_vectors() -> list[dict[str, str]]:
    output: list[dict[str, str]] = []

    for parameter_set in ("mlkem512", "mlkem768", "mlkem1024"):
        kem = MLKEM(parameter_set)
        seed_d = deterministic_bytes(0x10 + len(parameter_set))
        seed_z = deterministic_bytes(0x40 + len(parameter_set))
        randomness = deterministic_bytes(0x70 + len(parameter_set))

        key_pair = kem.derive_key_pair(seed_d, seed_z)
        encapsulation = kem.encapsulate_deterministic(key_pair.encapsulation_key, randomness)
        decapsulated = kem.decapsulate(encapsulation.ciphertext, key_pair.decapsulation_key)

        output.append(
            {
                "parameterSet": kem.parameters.name,
                "seedD": seed_d.hex(),
                "seedZ": seed_z.hex(),
                "randomness": randomness.hex(),
                "encapsulationKey": key_pair.encapsulation_key.hex(),
                "decapsulationKey": key_pair.decapsulation_key.hex(),
                "ciphertext": encapsulation.ciphertext.hex(),
                "sharedSecret": encapsulation.shared_secret.hex(),
                "decapsulatedSharedSecret": decapsulated.hex(),
            }
        )

    return output


def write_fixture() -> None:
    FIXTURE_PATH.write_text(json.dumps(build_vectors(), indent=2) + "\n", encoding="utf-8")


def run_swift_cross_test() -> None:
    command = " ".join(
        [
            "HOME=/tmp",
            "CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache",
            "SWIFTPM_PACKAGECACHE=/tmp/swiftpm-package-cache",
            "swift",
            "test",
            "--scratch-path",
            shlex.quote(str(SWIFT_SCRATCH_PATH)),
            "--filter",
            "swiftMatchesPythonReferenceVectors",
        ]
    )
    subprocess.run(
        ["/bin/zsh", "-lc", command],
        cwd=REPO_ROOT,
        check=True,
        text=True,
    )


def main() -> int:
    write_fixture()
    run_swift_cross_test()
    print("python reference vectors regenerated and validated by Swift")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
