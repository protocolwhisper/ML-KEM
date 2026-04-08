import Foundation

private let montgomeryZetas: [Int32] = [
    -1044, -758, -359, -1517, 1493, 1422, 287, 202,
    -171, 622, 1577, 182, 962, -1202, -1474, 1468,
    573, -1325, 264, 383, -829, 1458, -1602, -130,
    -681, 1017, 732, 608, -1542, 411, -205, -1571,
    1223, 652, -552, 1015, -1293, 1491, -282, -1544,
    516, -8, -320, -666, -1618, -1162, 126, 1469,
    -853, -90, -271, 830, 107, -1421, -247, -951,
    -398, 961, -1508, -725, 448, -1065, 677, -1275,
    -1103, 430, 555, 843, -1251, 871, 1550, 105,
    422, 587, 177, -235, -291, -460, 1574, 1653,
    -246, 778, 1159, -147, -777, 1483, -602, 1119,
    -1590, 644, -872, 349, 418, 329, -156, -75,
    817, 1097, 603, 610, 1322, -1285, -1465, 384,
    -1215, -136, 1218, -1335, -874, 220, -1187, -1659,
    -1185, -1530, -1278, 794, -1510, -854, -870, 478,
    -108, -308, 996, 991, 958, -1460, 1522, 1628,
]

private let montgomeryInverse: Int32 = 169
let standardZetas: [Int32] = montgomeryZetas.map { modQ($0 * montgomeryInverse) }
let pointwiseGammas: [Int32] = (0 ..< 128).map { index in
    let gamma = standardZetas[64 + (index / 2)]
    return index.isMultiple(of: 2) ? gamma : modQ(-gamma)
}
let inverseNTTScale: Int32 = 3303

@inline(__always)
func modQ(_ value: Int32) -> Int32 {
    var reduced = value % Int32(MLKEMParameters.q)
    if reduced < 0 {
        reduced += Int32(MLKEMParameters.q)
    }
    return reduced
}

@inline(__always)
private func modQ(_ value: Int64) -> Int32 {
    var reduced = value % Int64(MLKEMParameters.q)
    if reduced < 0 {
        reduced += Int64(MLKEMParameters.q)
    }
    return Int32(reduced)
}

@inline(__always)
func positiveRepresentative(_ value: Int16) -> UInt16 {
    UInt16(modQ(Int32(value)))
}

@inline(__always)
func multiplyModQ(_ lhs: Int32, _ rhs: Int32) -> Int32 {
    modQ(lhs * rhs)
}

@inline(__always)
func compressCoefficient(_ value: Int16, bits: Int) -> UInt16 {
    let numerator = (Int32(positiveRepresentative(value)) << bits) + Int32(MLKEMParameters.q / 2)
    let compressed = (numerator / Int32(MLKEMParameters.q)) & Int32((1 << bits) - 1)
    return UInt16(compressed)
}

@inline(__always)
func decompressCoefficient(_ value: UInt16, bits: Int) -> Int16 {
    let decompressed = (Int32(value) * Int32(MLKEMParameters.q) + Int32(1 << (bits - 1))) >> bits
    return Int16(modQ(decompressed))
}

func bitPack(_ values: [UInt16], bitsPerValue: Int) -> [UInt8] {
    let outputLength = values.count * bitsPerValue / 8
    var output = [UInt8](repeating: 0, count: outputLength)
    var accumulator: UInt64 = 0
    var accumulatorBits = 0
    var outputIndex = 0

    for value in values {
        accumulator |= UInt64(value) << UInt64(accumulatorBits)
        accumulatorBits += bitsPerValue

        while accumulatorBits >= 8 {
            output[outputIndex] = UInt8(accumulator & 0xFF)
            outputIndex += 1
            accumulator >>= 8
            accumulatorBits -= 8
        }
    }

    if accumulatorBits > 0, outputIndex < output.count {
        output[outputIndex] = UInt8(accumulator & 0xFF)
    }

    return output
}

func bitUnpack(_ bytes: [UInt8], bitsPerValue: Int, valueCount: Int) -> [UInt16] {
    var values = [UInt16]()
    values.reserveCapacity(valueCount)

    var accumulator: UInt64 = 0
    var accumulatorBits = 0
    var inputIndex = 0
    let mask = UInt64((1 << bitsPerValue) - 1)

    while values.count < valueCount {
        while accumulatorBits < bitsPerValue, inputIndex < bytes.count {
            accumulator |= UInt64(bytes[inputIndex]) << UInt64(accumulatorBits)
            inputIndex += 1
            accumulatorBits += 8
        }

        values.append(UInt16(accumulator & mask))
        accumulator >>= UInt64(bitsPerValue)
        accumulatorBits -= bitsPerValue
    }

    return values
}

func messageToPolynomial(_ message: [UInt8]) -> Polynomial {
    let bits = bitUnpack(message, bitsPerValue: 1, valueCount: MLKEMParameters.n)
    let coefficients = bits.map { bit in
        decompressCoefficient(bit, bits: 1)
    }
    return Polynomial(coefficients)
}

func polynomialToMessage(_ polynomial: Polynomial) -> [UInt8] {
    let bits = polynomial.coeffs.map { compressCoefficient($0, bits: 1) }
    return bitPack(bits, bitsPerValue: 1)
}

func samplePolynomialCBD(eta: Int, seed: [UInt8], nonce: UInt8) -> Polynomial {
    let input = seed + [nonce]
    let byteCount = eta * MLKEMParameters.n / 4
    let bytes = Keccak.shake256(input, outputLength: byteCount)
    return cbdPolynomial(eta: eta, bytes: bytes)
}

func cbdPolynomial(eta: Int, bytes: [UInt8]) -> Polynomial {
    var coefficients = [Int16](repeating: 0, count: MLKEMParameters.n)
    var bitIndex = 0

    for index in 0 ..< MLKEMParameters.n {
        var a = 0
        var b = 0

        for _ in 0 ..< eta {
            a += Int((bytes[bitIndex / 8] >> (bitIndex % 8)) & 1)
            bitIndex += 1
        }

        for _ in 0 ..< eta {
            b += Int((bytes[bitIndex / 8] >> (bitIndex % 8)) & 1)
            bitIndex += 1
        }

        coefficients[index] = Int16(a - b)
    }

    return Polynomial(coefficients)
}

func sampleNTT(seed: [UInt8]) -> Polynomial {
    var outputLength = 672

    while true {
        let buffer = Keccak.shake128(seed, outputLength: outputLength)
        var coefficients = [Int16]()
        coefficients.reserveCapacity(MLKEMParameters.n)

        var index = 0
        while coefficients.count < MLKEMParameters.n, index + 2 < buffer.count {
            let d1 = Int32(buffer[index]) | (Int32(buffer[index + 1] & 0x0F) << 8)
            let d2 = (Int32(buffer[index + 1]) >> 4) | (Int32(buffer[index + 2]) << 4)

            if d1 < Int32(MLKEMParameters.q) {
                coefficients.append(Int16(d1))
            }
            if coefficients.count < MLKEMParameters.n, d2 < Int32(MLKEMParameters.q) {
                coefficients.append(Int16(d2))
            }

            index += 3
        }

        if coefficients.count == MLKEMParameters.n {
            return Polynomial(coefficients)
        }

        outputLength += 168
    }
}

struct Polynomial: Equatable {
    var coeffs: [Int16]

    init(_ coeffs: [Int16]) {
        precondition(coeffs.count == MLKEMParameters.n, "Polynomial must have 256 coefficients.")
        self.coeffs = coeffs
    }

    init(repeating value: Int16 = 0) {
        coeffs = [Int16](repeating: value, count: MLKEMParameters.n)
    }

    func adding(_ other: Polynomial) -> Polynomial {
        Polynomial(zip(coeffs, other.coeffs).map { lhs, rhs in
            Int16(modQ(Int32(lhs) + Int32(rhs)))
        })
    }

    func subtracting(_ other: Polynomial) -> Polynomial {
        Polynomial(zip(coeffs, other.coeffs).map { lhs, rhs in
            Int16(modQ(Int32(lhs) - Int32(rhs)))
        })
    }

    func reduced() -> Polynomial {
        Polynomial(coeffs.map { Int16(modQ(Int32($0))) })
    }

    static func naiveMultiply(_ lhs: Polynomial, _ rhs: Polynomial) -> Polynomial {
        var convolution = [Int64](repeating: 0, count: MLKEMParameters.n * 2)

        for i in 0 ..< MLKEMParameters.n {
            let lhsValue = Int64(positiveRepresentative(lhs.coeffs[i]))
            for j in 0 ..< MLKEMParameters.n {
                let rhsValue = Int64(positiveRepresentative(rhs.coeffs[j]))
                convolution[i + j] += lhsValue * rhsValue
            }
        }

        for index in stride(from: convolution.count - 1, through: MLKEMParameters.n, by: -1) {
            convolution[index - MLKEMParameters.n] -= convolution[index]
        }

        return Polynomial((0 ..< MLKEMParameters.n).map { Int16(modQ(convolution[$0])) })
    }
}

protocol PolynomialEngine {
    var name: String { get }
    func forward(_ polys: inout [Polynomial]) throws
    func inverse(_ polys: inout [Polynomial]) throws
    func pointwiseAccumulate(lhs: [Polynomial], rhs: [Polynomial]) throws -> Polynomial
}

extension PolynomialEngine {
    func forward(_ poly: inout Polynomial) throws {
        var batch = [poly]
        try forward(&batch)
        poly = batch[0]
    }

    func inverse(_ poly: inout Polynomial) throws {
        var batch = [poly]
        try inverse(&batch)
        poly = batch[0]
    }
}

struct CPUPolynomialEngine: PolynomialEngine {
    let name = "cpu"

    func forward(_ polys: inout [Polynomial]) throws {
        for index in polys.indices {
            var coefficients = polys[index].coeffs.map(Int32.init)
            var k = 1

            var length = 128
            while length >= 2 {
                var start = 0
                while start < MLKEMParameters.n {
                    let zeta = standardZetas[k]
                    k += 1
                    for j in start ..< start + length {
                        let t = multiplyModQ(zeta, coefficients[j + length])
                        let value = coefficients[j]
                        coefficients[j] = modQ(value + t)
                        coefficients[j + length] = modQ(value - t)
                    }
                    start += length * 2
                }
                length >>= 1
            }

            polys[index] = Polynomial(coefficients.map { Int16($0) })
        }
    }

    func inverse(_ polys: inout [Polynomial]) throws {
        for index in polys.indices {
            var coefficients = polys[index].coeffs.map(Int32.init)
            var k = 127
            var length = 2

            while length <= 128 {
                var start = 0
                while start < MLKEMParameters.n {
                    let zeta = standardZetas[k]
                    k -= 1
                    for j in start ..< start + length {
                        let t = coefficients[j]
                        let u = coefficients[j + length]
                        coefficients[j] = modQ(t + u)
                        coefficients[j + length] = multiplyModQ(zeta, modQ(u - t))
                    }
                    start += length * 2
                }
                length <<= 1
            }

            for coefficientIndex in coefficients.indices {
                coefficients[coefficientIndex] = multiplyModQ(coefficients[coefficientIndex], inverseNTTScale)
            }

            polys[index] = Polynomial(coefficients.map { Int16($0) })
        }
    }

    func pointwiseAccumulate(lhs: [Polynomial], rhs: [Polynomial]) throws -> Polynomial {
        precondition(lhs.count == rhs.count, "Pointwise accumulation requires equal vector lengths.")

        var output = [Int16](repeating: 0, count: MLKEMParameters.n)

        for base in 0 ..< 128 {
            let gamma = pointwiseGammas[base]
            var accum0: Int32 = 0
            var accum1: Int32 = 0

            for index in lhs.indices {
                let offset = base * 2
                let a0 = Int32(lhs[index].coeffs[offset])
                let a1 = Int32(lhs[index].coeffs[offset + 1])
                let b0 = Int32(rhs[index].coeffs[offset])
                let b1 = Int32(rhs[index].coeffs[offset + 1])

                let c0 = modQ(
                    multiplyModQ(a0, b0) +
                        multiplyModQ(gamma, multiplyModQ(a1, b1))
                )
                let c1 = modQ(
                    multiplyModQ(a0, b1) +
                        multiplyModQ(a1, b0)
                )

                accum0 = modQ(accum0 + c0)
                accum1 = modQ(accum1 + c1)
            }

            output[base * 2] = Int16(accum0)
            output[(base * 2) + 1] = Int16(accum1)
        }

        return Polynomial(output)
    }
}
