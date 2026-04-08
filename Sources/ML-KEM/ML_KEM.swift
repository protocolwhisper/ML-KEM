import Foundation
#if canImport(Security)
import Security
#endif

public struct MLKEM {
    public let parameterSet: MLKEMParameterSet
    public let backend: MLKEMBackend

    let parameters: MLKEMParameters
    private let engine: any PolynomialEngine

    public init(
        parameterSet: MLKEMParameterSet = .mlkem768,
        backend: MLKEMBackend = .automatic
    ) throws {
        self.parameterSet = parameterSet
        self.backend = backend
        parameters = parameterSet.parameters
        engine = try MLKEM.makeEngine(for: backend)
    }

    public var implementationName: String {
        engine.name
    }

    public func generateKeyPair() throws -> MLKEMKeyPair {
        try keyGenInternal(seedD: randomBytes(count: MLKEMParameters.symBytes), seedZ: randomBytes(count: MLKEMParameters.symBytes))
    }

    public func deriveKeyPair(seedD: [UInt8], seedZ: [UInt8]) throws -> MLKEMKeyPair {
        try keyGenInternal(seedD: seedD, seedZ: seedZ)
    }

    public func encapsulate(using encapsulationKey: [UInt8]) throws -> MLKEMEncapsulation {
        try validateEncapsulationKey(encapsulationKey)
        return try encapsulateInternal(using: encapsulationKey, randomness: randomBytes(count: MLKEMParameters.symBytes))
    }

    public func encapsulate(using encapsulationKey: [UInt8], randomness: [UInt8]) throws -> MLKEMEncapsulation {
        try validateEncapsulationKey(encapsulationKey)
        return try encapsulateInternal(using: encapsulationKey, randomness: randomness)
    }

    public func decapsulate(ciphertext: [UInt8], using decapsulationKey: [UInt8]) throws -> [UInt8] {
        try validateDecapsulationInput(decapsulationKey: decapsulationKey, ciphertext: ciphertext)
        return try decapsulateInternal(ciphertext: ciphertext, using: decapsulationKey)
    }

    func keyGenInternal(seedD: [UInt8], seedZ: [UInt8]) throws -> MLKEMKeyPair {
        try requireLength(seedD, expected: MLKEMParameters.symBytes)
        try requireLength(seedZ, expected: MLKEMParameters.symBytes)

        let (encapsulationKey, decryptionKeyPKE) = try kpkeKeyGen(seed: seedD)
        let decapsulationKey =
            decryptionKeyPKE +
            encapsulationKey +
            Keccak.sha3_256(encapsulationKey) +
            seedZ

        return MLKEMKeyPair(encapsulationKey: encapsulationKey, decapsulationKey: decapsulationKey)
    }

    func encapsulateInternal(using encapsulationKey: [UInt8], randomness: [UInt8]) throws -> MLKEMEncapsulation {
        try requireLength(encapsulationKey, expected: parameters.publicKeyBytes)
        try requireLength(randomness, expected: MLKEMParameters.symBytes)

        let kr = Keccak.sha3_512(randomness + Keccak.sha3_256(encapsulationKey))
        let sharedSecret = Array(kr[0 ..< MLKEMParameters.sharedSecretBytes])
        let encryptionRandomness = Array(kr[MLKEMParameters.sharedSecretBytes ..< (2 * MLKEMParameters.sharedSecretBytes)])
        let ciphertext = try kpkeEncrypt(encapsulationKey: encapsulationKey, message: randomness, randomness: encryptionRandomness)

        return MLKEMEncapsulation(sharedSecret: sharedSecret, ciphertext: ciphertext)
    }

    func decapsulateInternal(ciphertext: [UInt8], using decapsulationKey: [UInt8]) throws -> [UInt8] {
        try requireLength(ciphertext, expected: parameters.ciphertextBytes)
        try requireLength(decapsulationKey, expected: parameters.decapsulationKeyBytes)

        let dkPKE = Array(decapsulationKey[0 ..< parameters.secretKeyBytes])
        let embeddedEncapsulationKey = Array(decapsulationKey[parameters.secretKeyBytes ..< (parameters.secretKeyBytes + parameters.publicKeyBytes)])
        let hashOffset = parameters.secretKeyBytes + parameters.publicKeyBytes
        let encapsulationKeyHash = Array(decapsulationKey[hashOffset ..< hashOffset + MLKEMParameters.symBytes])
        let rejectionKey = Array(decapsulationKey.suffix(MLKEMParameters.symBytes))

        let messagePrime = try kpkeDecrypt(ciphertext: ciphertext, decryptionKey: dkPKE)
        let krPrime = Keccak.sha3_512(messagePrime + encapsulationKeyHash)
        let sharedSecretPrime = Array(krPrime[0 ..< MLKEMParameters.sharedSecretBytes])
        let encryptionRandomnessPrime = Array(krPrime[MLKEMParameters.sharedSecretBytes ..< (2 * MLKEMParameters.sharedSecretBytes)])
        let ciphertextPrime = try kpkeEncrypt(
            encapsulationKey: embeddedEncapsulationKey,
            message: messagePrime,
            randomness: encryptionRandomnessPrime
        )

        let fallbackKey = Keccak.shake256(rejectionKey + ciphertext, outputLength: MLKEMParameters.sharedSecretBytes)
        let useFallback = !constantTimeEqual(ciphertext, ciphertextPrime)
        return constantTimeSelect(primary: sharedSecretPrime, fallback: fallbackKey, useFallback: useFallback)
    }

    func validateEncapsulationKey(_ encapsulationKey: [UInt8]) throws {
        try requireLength(encapsulationKey, expected: parameters.publicKeyBytes)

        let encodedPolynomials = Array(encapsulationKey[0 ..< parameters.polyVectorBytes])
        let values = bitUnpack(encodedPolynomials, bitsPerValue: MLKEMParameters.polyByteEncodeBits, valueCount: parameters.k * MLKEMParameters.n)
        if values.contains(where: { Int($0) >= MLKEMParameters.q }) {
            throw MLKEMError.invalidEncapsulationKey
        }
    }

    func validateDecapsulationInput(decapsulationKey: [UInt8], ciphertext: [UInt8]) throws {
        try requireLength(ciphertext, expected: parameters.ciphertextBytes)
        try requireLength(decapsulationKey, expected: parameters.decapsulationKeyBytes)

        let embeddedEncapsulationKey = Array(decapsulationKey[parameters.secretKeyBytes ..< (parameters.secretKeyBytes + parameters.publicKeyBytes)])
        let expectedHash = Keccak.sha3_256(embeddedEncapsulationKey)
        let storedHashOffset = parameters.secretKeyBytes + parameters.publicKeyBytes
        let storedHash = Array(decapsulationKey[storedHashOffset ..< storedHashOffset + MLKEMParameters.symBytes])

        if expectedHash != storedHash {
            throw MLKEMError.invalidDecapsulationInput
        }
    }

    private func kpkeKeyGen(seed: [UInt8]) throws -> (encapsulationKey: [UInt8], decryptionKey: [UInt8]) {
        try requireLength(seed, expected: MLKEMParameters.symBytes)

        let hashed = Keccak.sha3_512(seed + [UInt8(parameters.k)])
        let rho = Array(hashed[0 ..< MLKEMParameters.symBytes])
        let sigma = Array(hashed[MLKEMParameters.symBytes ..< (2 * MLKEMParameters.symBytes)])
        let matrix = generateMatrix(seed: rho, transposed: false)

        var nonce: UInt8 = 0
        var secretVector = sampleVector(eta: parameters.eta1, seed: sigma, nonce: &nonce)
        var errorVector = sampleVector(eta: parameters.eta1, seed: sigma, nonce: &nonce)
        try engine.forward(&secretVector)
        try engine.forward(&errorVector)

        var publicVector = [Polynomial]()
        publicVector.reserveCapacity(parameters.k)
        for row in matrix {
            let product = try engine.pointwiseAccumulate(lhs: row, rhs: secretVector)
            publicVector.append(product.adding(errorVector[publicVector.count]).reduced())
        }

        let encapsulationKey = encodeFieldVector(publicVector) + rho
        let decryptionKey = encodeFieldVector(secretVector)
        return (encapsulationKey, decryptionKey)
    }

    private func kpkeEncrypt(encapsulationKey: [UInt8], message: [UInt8], randomness: [UInt8]) throws -> [UInt8] {
        try requireLength(encapsulationKey, expected: parameters.publicKeyBytes)
        try requireLength(message, expected: MLKEMParameters.symBytes)
        try requireLength(randomness, expected: MLKEMParameters.symBytes)

        let publicVectorBytes = Array(encapsulationKey[0 ..< parameters.polyVectorBytes])
        let rho = Array(encapsulationKey[parameters.polyVectorBytes ..< parameters.publicKeyBytes])
        let publicVector = decodeFieldVector(publicVectorBytes, polynomialCount: parameters.k)
        let transposedMatrix = generateMatrix(seed: rho, transposed: true)
        let messagePolynomial = messageToPolynomial(message)

        var nonce: UInt8 = 0
        var y = sampleVector(eta: parameters.eta1, seed: randomness, nonce: &nonce)
        let e1 = sampleVector(eta: parameters.eta2, seed: randomness, nonce: &nonce)
        let e2 = samplePolynomialCBD(eta: parameters.eta2, seed: randomness, nonce: nonce)
        try engine.forward(&y)

        var u = [Polynomial]()
        u.reserveCapacity(parameters.k)
        for row in transposedMatrix {
            u.append(try engine.pointwiseAccumulate(lhs: row, rhs: y))
        }
        try engine.inverse(&u)

        var v = try engine.pointwiseAccumulate(lhs: publicVector, rhs: y)
        try engine.inverse(&v)

        for index in u.indices {
            u[index] = u[index].adding(e1[index]).reduced()
        }
        v = v.adding(e2).adding(messagePolynomial).reduced()

        return encodeCompressedVector(u, bits: parameters.du) + encodeCompressedPolynomial(v, bits: parameters.dv)
    }

    private func kpkeDecrypt(ciphertext: [UInt8], decryptionKey: [UInt8]) throws -> [UInt8] {
        try requireLength(ciphertext, expected: parameters.ciphertextBytes)
        try requireLength(decryptionKey, expected: parameters.secretKeyBytes)

        let c1 = Array(ciphertext[0 ..< parameters.compressedPolyVectorBytes])
        let c2 = Array(ciphertext[parameters.compressedPolyVectorBytes ..< parameters.ciphertextBytes])

        var u = decodeCompressedVector(c1, bits: parameters.du, polynomialCount: parameters.k)
        let v = decodeCompressedPolynomial(c2, bits: parameters.dv)
        let secretVector = decodeFieldVector(decryptionKey, polynomialCount: parameters.k)

        try engine.forward(&u)
        var w = try engine.pointwiseAccumulate(lhs: secretVector, rhs: u)
        try engine.inverse(&w)

        return polynomialToMessage(v.subtracting(w).reduced())
    }

    private func generateMatrix(seed: [UInt8], transposed: Bool) -> [[Polynomial]] {
        precondition(seed.count == MLKEMParameters.symBytes)

        return (0 ..< parameters.k).map { row in
            (0 ..< parameters.k).map { column in
                let x = transposed ? UInt8(row) : UInt8(column)
                let y = transposed ? UInt8(column) : UInt8(row)
                return sampleNTT(seed: seed + [x, y])
            }
        }
    }

    private func sampleVector(eta: Int, seed: [UInt8], nonce: inout UInt8) -> [Polynomial] {
        (0 ..< parameters.k).map { _ in
            defer { nonce &+= 1 }
            return samplePolynomialCBD(eta: eta, seed: seed, nonce: nonce)
        }
    }

    private func encodeFieldVector(_ vector: [Polynomial]) -> [UInt8] {
        vector.flatMap(encodeFieldPolynomial)
    }

    private func decodeFieldVector(_ bytes: [UInt8], polynomialCount: Int) -> [Polynomial] {
        let polySize = MLKEMParameters.polyBytes
        return (0 ..< polynomialCount).map { index in
            let start = index * polySize
            let end = start + polySize
            return decodeFieldPolynomial(Array(bytes[start ..< end]))
        }
    }

    private func encodeFieldPolynomial(_ polynomial: Polynomial) -> [UInt8] {
        let values = polynomial.coeffs.map(positiveRepresentative)
        return bitPack(values, bitsPerValue: MLKEMParameters.polyByteEncodeBits)
    }

    private func decodeFieldPolynomial(_ bytes: [UInt8]) -> Polynomial {
        let values = bitUnpack(bytes, bitsPerValue: MLKEMParameters.polyByteEncodeBits, valueCount: MLKEMParameters.n)
        let coefficients = values.map { Int16(modQ(Int32($0))) }
        return Polynomial(coefficients)
    }

    private func encodeCompressedVector(_ vector: [Polynomial], bits: Int) -> [UInt8] {
        vector.flatMap { encodeCompressedPolynomial($0, bits: bits) }
    }

    private func decodeCompressedVector(_ bytes: [UInt8], bits: Int, polynomialCount: Int) -> [Polynomial] {
        let polySize = MLKEMParameters.n * bits / 8
        return (0 ..< polynomialCount).map { index in
            let start = index * polySize
            let end = start + polySize
            return decodeCompressedPolynomial(Array(bytes[start ..< end]), bits: bits)
        }
    }

    private func encodeCompressedPolynomial(_ polynomial: Polynomial, bits: Int) -> [UInt8] {
        bitPack(polynomial.coeffs.map { compressCoefficient($0, bits: bits) }, bitsPerValue: bits)
    }

    private func decodeCompressedPolynomial(_ bytes: [UInt8], bits: Int) -> Polynomial {
        let values = bitUnpack(bytes, bitsPerValue: bits, valueCount: MLKEMParameters.n)
        let coefficients = values.map { decompressCoefficient($0, bits: bits) }
        return Polynomial(coefficients)
    }

    private func requireLength(_ bytes: [UInt8], expected: Int) throws {
        if bytes.count != expected {
            throw MLKEMError.invalidLength(expected: expected, actual: bytes.count)
        }
    }

    private static func makeEngine(for backend: MLKEMBackend) throws -> any PolynomialEngine {
        switch backend {
        case .cpu:
            return CPUPolynomialEngine()
        case .automatic:
            #if canImport(Metal)
            if let engine = try? MetalPolynomialEngine() {
                return engine
            }
            #endif
            return CPUPolynomialEngine()
        case .metal:
            #if canImport(Metal)
            return try MetalPolynomialEngine()
            #else
            throw MLKEMError.metalUnavailable
            #endif
        }
    }

    private func randomBytes(count: Int) throws -> [UInt8] {
        #if canImport(Security)
        var bytes = [UInt8](repeating: 0, count: count)
        let status = SecRandomCopyBytes(kSecRandomDefault, count, &bytes)
        if status != errSecSuccess {
            throw MLKEMError.randomnessUnavailable
        }
        return bytes
        #else
        throw MLKEMError.randomnessUnavailable
        #endif
    }
}

func constantTimeEqual(_ lhs: [UInt8], _ rhs: [UInt8]) -> Bool {
    guard lhs.count == rhs.count else {
        return false
    }

    var diff: UInt8 = 0
    for index in lhs.indices {
        diff |= lhs[index] ^ rhs[index]
    }
    return diff == 0
}

func constantTimeSelect(primary: [UInt8], fallback: [UInt8], useFallback: Bool) -> [UInt8] {
    precondition(primary.count == fallback.count, "Selections must have equal length.")
    let mask: UInt8 = useFallback ? 0xFF : 0x00

    return zip(primary, fallback).map { primaryByte, fallbackByte in
        (primaryByte & ~mask) | (fallbackByte & mask)
    }
}
