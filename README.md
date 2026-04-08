# ML-KEM in Metal

Swift package implementing ML-KEM-512, ML-KEM-768, and ML-KEM-1024 with:

- a CPU reference path for correctness,
- a Metal backend for NTT and pointwise polynomial products,
- SHA3-256, SHA3-512, SHAKE128, and SHAKE256 implemented in Swift,
- deterministic tests for key generation, encapsulation, decapsulation, and CPU/Metal parity,
- a Python reference implementation for cross-checking deterministic vectors.

## Usage

```swift
import ML_KEM

let kem = try MLKEM(parameterSet: .mlkem768, backend: .automatic)
let keyPair = try kem.generateKeyPair()
let encapsulation = try kem.encapsulate(using: keyPair.encapsulationKey)
let sharedSecret = try kem.decapsulate(
    ciphertext: encapsulation.ciphertext,
    using: keyPair.decapsulationKey
)

assert(sharedSecret == encapsulation.sharedSecret)
```

`backend: .automatic` prefers Metal when a device is available and falls back to the CPU implementation otherwise.

## Notes

- The package compiles the `.metal` shader source at runtime through the Metal API, so it does not depend on the standalone `xcrun metal` tool being installed.
- The public API performs the FIPS 203 encapsulation-key and decapsulation-input checks before `encapsulate` and `decapsulate`.

## Python Cross-Check

There is a pure-Python reference port in `python/mlkem_reference.py` and a comparison script in `scripts/cross_test_python_against_swift.py`.

Run:

```bash
python3 scripts/cross_test_python_against_swift.py
```

The script drives the Python implementation and the Swift executable target `MLKEMVectors` with the same deterministic seeds, then compares keypairs, ciphertexts, shared secrets, and decapsulation results for ML-KEM-512, ML-KEM-768, and ML-KEM-1024.
