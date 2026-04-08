import Foundation

public enum MLKEMParameterSet: String, CaseIterable {
    case mlkem512 = "ML-KEM-512"
    case mlkem768 = "ML-KEM-768"
    case mlkem1024 = "ML-KEM-1024"
}

public enum MLKEMBackend {
    case automatic
    case cpu
    case metal
}

public struct MLKEMKeyPair: Equatable {
    public let encapsulationKey: [UInt8]
    public let decapsulationKey: [UInt8]

    public init(encapsulationKey: [UInt8], decapsulationKey: [UInt8]) {
        self.encapsulationKey = encapsulationKey
        self.decapsulationKey = decapsulationKey
    }
}

public struct MLKEMEncapsulation: Equatable {
    public let sharedSecret: [UInt8]
    public let ciphertext: [UInt8]

    public init(sharedSecret: [UInt8], ciphertext: [UInt8]) {
        self.sharedSecret = sharedSecret
        self.ciphertext = ciphertext
    }
}

public enum MLKEMError: Error, Equatable, LocalizedError {
    case invalidLength(expected: Int, actual: Int)
    case invalidEncapsulationKey
    case invalidDecapsulationInput
    case randomnessUnavailable
    case metalUnavailable
    case metalCompilationFailed(String)
    case metalExecutionFailed(String)

    public var errorDescription: String? {
        switch self {
        case let .invalidLength(expected, actual):
            return "Invalid byte length. Expected \(expected), received \(actual)."
        case .invalidEncapsulationKey:
            return "The encapsulation key failed ML-KEM input validation."
        case .invalidDecapsulationInput:
            return "The decapsulation key or ciphertext failed ML-KEM input validation."
        case .randomnessUnavailable:
            return "Secure randomness generation failed."
        case .metalUnavailable:
            return "Metal is unavailable on this system."
        case let .metalCompilationFailed(message):
            return "Metal shader compilation failed: \(message)"
        case let .metalExecutionFailed(message):
            return "Metal command execution failed: \(message)"
        }
    }
}

struct MLKEMParameters {
    static let n = 256
    static let q = 3329
    static let symBytes = 32
    static let sharedSecretBytes = 32
    static let polyByteEncodeBits = 12
    static let polyBytes = n * polyByteEncodeBits / 8

    let parameterSet: MLKEMParameterSet
    let k: Int
    let eta1: Int
    let eta2: Int
    let du: Int
    let dv: Int

    var polyVectorBytes: Int { k * Self.polyBytes }
    var publicKeyBytes: Int { polyVectorBytes + Self.symBytes }
    var secretKeyBytes: Int { polyVectorBytes }
    var compressedPolyVectorBytes: Int { k * Self.n * du / 8 }
    var compressedPolyBytes: Int { Self.n * dv / 8 }
    var ciphertextBytes: Int { compressedPolyVectorBytes + compressedPolyBytes }
    var decapsulationKeyBytes: Int { secretKeyBytes + publicKeyBytes + 2 * Self.symBytes }
}

extension MLKEMParameterSet {
    var parameters: MLKEMParameters {
        switch self {
        case .mlkem512:
            return MLKEMParameters(parameterSet: self, k: 2, eta1: 3, eta2: 2, du: 10, dv: 4)
        case .mlkem768:
            return MLKEMParameters(parameterSet: self, k: 3, eta1: 2, eta2: 2, du: 10, dv: 4)
        case .mlkem1024:
            return MLKEMParameters(parameterSet: self, k: 4, eta1: 2, eta2: 2, du: 11, dv: 5)
        }
    }
}
