import Testing
import Foundation
@testable import ML_KEM

@Test("Deterministic ML-KEM round trips for all parameter sets")
func deterministicRoundTripAcrossParameterSets() throws {
    for parameterSet in MLKEMParameterSet.allCases {
        let kem = try MLKEM(parameterSet: parameterSet, backend: .cpu)
        let keyPair = try kem.keyGenInternal(seedD: seededBytes(tag: 0x11), seedZ: seededBytes(tag: 0x22))
        let encapsulation = try kem.encapsulateInternal(using: keyPair.encapsulationKey, randomness: seededBytes(tag: 0x33))
        let decapsulated = try kem.decapsulateInternal(ciphertext: encapsulation.ciphertext, using: keyPair.decapsulationKey)

        #expect(decapsulated == encapsulation.sharedSecret)
        #expect(keyPair.encapsulationKey.count == parameterSet.parameters.publicKeyBytes)
        #expect(keyPair.decapsulationKey.count == parameterSet.parameters.decapsulationKeyBytes)
        #expect(encapsulation.ciphertext.count == parameterSet.parameters.ciphertextBytes)
    }
}

@Test("Tampered ciphertext triggers implicit rejection")
func tamperedCiphertextRejects() throws {
    let kem = try MLKEM(parameterSet: .mlkem512, backend: .cpu)
    let keyPair = try kem.keyGenInternal(seedD: seededBytes(tag: 0x44), seedZ: seededBytes(tag: 0x55))
    let encapsulation = try kem.encapsulateInternal(using: keyPair.encapsulationKey, randomness: seededBytes(tag: 0x66))
    var tamperedCiphertext = encapsulation.ciphertext
    tamperedCiphertext[0] ^= 0x01

    let decapsulated = try kem.decapsulateInternal(ciphertext: tamperedCiphertext, using: keyPair.decapsulationKey)
    #expect(decapsulated != encapsulation.sharedSecret)
}

@Test("NTT multiply matches schoolbook multiplication")
func nttMultiplyMatchesSchoolbook() throws {
    let engine = CPUPolynomialEngine()
    var lhs = deterministicPolynomial(tag: 0x77)
    var rhs = deterministicPolynomial(tag: 0x88)

    let expected = Polynomial.naiveMultiply(lhs, rhs)
    try engine.forward(&lhs)
    try engine.forward(&rhs)
    var product = try engine.pointwiseAccumulate(lhs: [lhs], rhs: [rhs])
    try engine.inverse(&product)

    #expect(product == expected)
}

@Test("Metal backend matches CPU backend when available")
func metalMatchesCPUWhenAvailable() throws {
    let cpu = try MLKEM(parameterSet: .mlkem512, backend: .cpu)
    guard let metal = try? MLKEM(parameterSet: .mlkem512, backend: .metal) else {
        return
    }

    let seedD = seededBytes(tag: 0x99)
    let seedZ = seededBytes(tag: 0xAA)
    let randomness = seededBytes(tag: 0xBB)
    let cpuKeyPair = try cpu.keyGenInternal(seedD: seedD, seedZ: seedZ)
    let metalKeyPair = try metal.keyGenInternal(seedD: seedD, seedZ: seedZ)
    let cpuEncapsulation = try cpu.encapsulateInternal(using: cpuKeyPair.encapsulationKey, randomness: randomness)
    let metalEncapsulation = try metal.encapsulateInternal(using: metalKeyPair.encapsulationKey, randomness: randomness)

    #expect(cpuKeyPair == metalKeyPair)
    #expect(cpuEncapsulation == metalEncapsulation)
}

@Test("Swift matches Python-generated deterministic vectors")
func swiftMatchesPythonReferenceVectors() throws {
    let resourceURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appending(path: "Fixtures")
        .appending(path: "python_vectors.json")
    let data = try Data(contentsOf: resourceURL)
    let vectors = try JSONDecoder().decode([PythonReferenceVector].self, from: data)

    for vector in vectors {
        let parameterSet = try #require(parseParameterSet(named: vector.parameterSet))
        let kem = try MLKEM(parameterSet: parameterSet, backend: .cpu)
        let keyPair = try kem.deriveKeyPair(seedD: vector.seedD.hexBytes, seedZ: vector.seedZ.hexBytes)
        let encapsulation = try kem.encapsulate(using: keyPair.encapsulationKey, randomness: vector.randomness.hexBytes)
        let decapsulated = try kem.decapsulate(ciphertext: encapsulation.ciphertext, using: keyPair.decapsulationKey)

        #expect(keyPair.encapsulationKey.hexString == vector.encapsulationKey)
        #expect(keyPair.decapsulationKey.hexString == vector.decapsulationKey)
        #expect(encapsulation.ciphertext.hexString == vector.ciphertext)
        #expect(encapsulation.sharedSecret.hexString == vector.sharedSecret)
        #expect(decapsulated.hexString == vector.decapsulatedSharedSecret)
    }
}

private struct PythonReferenceVector: Decodable {
    let parameterSet: String
    let seedD: String
    let seedZ: String
    let randomness: String
    let encapsulationKey: String
    let decapsulationKey: String
    let ciphertext: String
    let sharedSecret: String
    let decapsulatedSharedSecret: String
}

private func parseParameterSet(named name: String) -> MLKEMParameterSet? {
    switch name {
    case "ML-KEM-512":
        return .mlkem512
    case "ML-KEM-768":
        return .mlkem768
    case "ML-KEM-1024":
        return .mlkem1024
    default:
        return nil
    }
}

private func seededBytes(tag: UInt8) -> [UInt8] {
    Keccak.shake256([tag], outputLength: MLKEMParameters.symBytes)
}

private func deterministicPolynomial(tag: UInt8) -> Polynomial {
    let packed = Keccak.shake256([tag], outputLength: MLKEMParameters.polyBytes)
    let values = bitUnpack(packed, bitsPerValue: MLKEMParameters.polyByteEncodeBits, valueCount: MLKEMParameters.n)
    return Polynomial(values.map { Int16(modQ(Int32($0))) })
}

private extension String {
    var hexBytes: [UInt8] {
        var bytes = [UInt8]()
        bytes.reserveCapacity(count / 2)
        var index = startIndex
        while index < endIndex {
            let next = self.index(index, offsetBy: 2)
            let byte = UInt8(self[index ..< next], radix: 16)!
            bytes.append(byte)
            index = next
        }
        return bytes
    }
}

private extension [UInt8] {
    var hexString: String {
        map { String(format: "%02x", $0) }.joined()
    }
}
