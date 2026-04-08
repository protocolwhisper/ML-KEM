import Foundation
import ML_KEM
#if canImport(Darwin)
import Darwin
#endif

struct VectorOutput: Encodable {
    let parameterSet: String
    let backend: String
    let seedD: String
    let seedZ: String
    let randomness: String
    let encapsulationKey: String
    let decapsulationKey: String
    let ciphertext: String
    let sharedSecret: String
    let decapsulatedSharedSecret: String
}

enum CLIError: Error, CustomStringConvertible {
    case missingOption(String)
    case invalidOption(String)
    case invalidHex(String)

    var description: String {
        switch self {
        case let .missingOption(option):
            return "Missing required option \(option)."
        case let .invalidOption(option):
            return "Invalid option value for \(option)."
        case let .invalidHex(option):
            return "Expected even-length hex for \(option)."
        }
    }
}

struct Configuration {
    let parameterSet: MLKEMParameterSet
    let backend: MLKEMBackend
    let seedD: [UInt8]
    let seedZ: [UInt8]
    let randomness: [UInt8]
}

@main
enum MLKEMVectorsMain {
    static func main() throws {
        do {
            let configuration = try parseConfiguration(arguments: Array(CommandLine.arguments.dropFirst()))
            let kem = try MLKEM(parameterSet: configuration.parameterSet, backend: configuration.backend)
            let keyPair = try kem.deriveKeyPair(seedD: configuration.seedD, seedZ: configuration.seedZ)
            let encapsulation = try kem.encapsulate(
                using: keyPair.encapsulationKey,
                randomness: configuration.randomness
            )
            let decapsulated = try kem.decapsulate(
                ciphertext: encapsulation.ciphertext,
                using: keyPair.decapsulationKey
            )

            let output = VectorOutput(
                parameterSet: configuration.parameterSet.rawValue,
                backend: kem.implementationName,
                seedD: hex(configuration.seedD),
                seedZ: hex(configuration.seedZ),
                randomness: hex(configuration.randomness),
                encapsulationKey: hex(keyPair.encapsulationKey),
                decapsulationKey: hex(keyPair.decapsulationKey),
                ciphertext: hex(encapsulation.ciphertext),
                sharedSecret: hex(encapsulation.sharedSecret),
                decapsulatedSharedSecret: hex(decapsulated)
            )

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(output)
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data([0x0A]))
        } catch let error as CLIError {
            FileHandle.standardError.write(Data("error: \(error.description)\n".utf8))
            Foundation.exit(2)
        }
    }

    private static func parseConfiguration(arguments: [String]) throws -> Configuration {
        var values = [String: String]()
        var index = 0

        while index < arguments.count {
            let argument = arguments[index]
            guard argument.hasPrefix("--") else {
                throw CLIError.invalidOption(argument)
            }
            guard index + 1 < arguments.count else {
                throw CLIError.missingOption(argument)
            }
            values[argument] = arguments[index + 1]
            index += 2
        }

        guard let parameterSetRaw = values["--parameter-set"] else {
            throw CLIError.missingOption("--parameter-set")
        }
        guard let parameterSet = parseParameterSet(parameterSetRaw) else {
            throw CLIError.invalidOption("--parameter-set")
        }

        let backendRaw = values["--backend"] ?? "cpu"
        guard let backend = parseBackend(backendRaw) else {
            throw CLIError.invalidOption("--backend")
        }

        guard let seedDRaw = values["--seed-d"] else {
            throw CLIError.missingOption("--seed-d")
        }
        guard let seedZRaw = values["--seed-z"] else {
            throw CLIError.missingOption("--seed-z")
        }
        guard let randomnessRaw = values["--randomness"] else {
            throw CLIError.missingOption("--randomness")
        }

        return Configuration(
            parameterSet: parameterSet,
            backend: backend,
            seedD: try parseHex(seedDRaw, option: "--seed-d"),
            seedZ: try parseHex(seedZRaw, option: "--seed-z"),
            randomness: try parseHex(randomnessRaw, option: "--randomness")
        )
    }

    private static func parseParameterSet(_ rawValue: String) -> MLKEMParameterSet? {
        switch rawValue.lowercased() {
        case "mlkem512", "ml-kem-512":
            return .mlkem512
        case "mlkem768", "ml-kem-768":
            return .mlkem768
        case "mlkem1024", "ml-kem-1024":
            return .mlkem1024
        default:
            return nil
        }
    }

    private static func parseBackend(_ rawValue: String) -> MLKEMBackend? {
        switch rawValue.lowercased() {
        case "automatic", "auto":
            return .automatic
        case "cpu":
            return .cpu
        case "metal":
            return .metal
        default:
            return nil
        }
    }

    private static func parseHex(_ rawValue: String, option: String) throws -> [UInt8] {
        guard rawValue.count.isMultiple(of: 2) else {
            throw CLIError.invalidHex(option)
        }

        var bytes = [UInt8]()
        bytes.reserveCapacity(rawValue.count / 2)
        var index = rawValue.startIndex
        while index < rawValue.endIndex {
            let nextIndex = rawValue.index(index, offsetBy: 2)
            let byteString = rawValue[index ..< nextIndex]
            guard let byte = UInt8(byteString, radix: 16) else {
                throw CLIError.invalidHex(option)
            }
            bytes.append(byte)
            index = nextIndex
        }
        return bytes
    }

    private static func hex(_ bytes: [UInt8]) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }
}
