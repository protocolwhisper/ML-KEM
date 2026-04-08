import Foundation

enum Keccak {
    private static let rotationOffsets: [UInt64] = [
        0, 1, 62, 28, 27,
        36, 44, 6, 55, 20,
        3, 10, 43, 25, 39,
        41, 45, 15, 21, 8,
        18, 2, 61, 56, 14,
    ]

    private static let roundConstants: [UInt64] = [
        0x0000000000000001, 0x0000000000008082,
        0x800000000000808A, 0x8000000080008000,
        0x000000000000808B, 0x0000000080000001,
        0x8000000080008081, 0x8000000000008009,
        0x000000000000008A, 0x0000000000000088,
        0x0000000080008009, 0x000000008000000A,
        0x000000008000808B, 0x800000000000008B,
        0x8000000000008089, 0x8000000000008003,
        0x8000000000008002, 0x8000000000000080,
        0x000000000000800A, 0x800000008000000A,
        0x8000000080008081, 0x8000000000008080,
        0x0000000080000001, 0x8000000080008008,
    ]

    static func sha3_256(_ input: [UInt8]) -> [UInt8] {
        sponge(input: input, rate: 136, delimitedSuffix: 0x06, outputLength: 32)
    }

    static func sha3_512(_ input: [UInt8]) -> [UInt8] {
        sponge(input: input, rate: 72, delimitedSuffix: 0x06, outputLength: 64)
    }

    static func shake128(_ input: [UInt8], outputLength: Int) -> [UInt8] {
        sponge(input: input, rate: 168, delimitedSuffix: 0x1F, outputLength: outputLength)
    }

    static func shake256(_ input: [UInt8], outputLength: Int) -> [UInt8] {
        sponge(input: input, rate: 136, delimitedSuffix: 0x1F, outputLength: outputLength)
    }

    private static func sponge(
        input: [UInt8],
        rate: Int,
        delimitedSuffix: UInt8,
        outputLength: Int
    ) -> [UInt8] {
        var state = [UInt64](repeating: 0, count: 25)
        var offset = 0

        while input.count - offset >= rate {
            absorbBlock(Array(input[offset ..< offset + rate]), into: &state)
            permute(&state)
            offset += rate
        }

        var finalBlock = [UInt8](repeating: 0, count: rate)
        if offset < input.count {
            let tail = input.count - offset
            finalBlock[0 ..< tail] = input[offset ..< input.count]
        }
        finalBlock[input.count - offset] ^= delimitedSuffix
        finalBlock[rate - 1] ^= 0x80
        absorbBlock(finalBlock, into: &state)
        permute(&state)

        var output = [UInt8]()
        output.reserveCapacity(outputLength)
        while output.count < outputLength {
            output.append(contentsOf: squeezeBlock(from: state, rate: rate))
            if output.count < outputLength {
                permute(&state)
            }
        }

        return Array(output.prefix(outputLength))
    }

    private static func absorbBlock(_ block: [UInt8], into state: inout [UInt64]) {
        for lane in 0 ..< block.count / 8 {
            var value: UInt64 = 0
            for shift in 0 ..< 8 {
                value |= UInt64(block[(lane * 8) + shift]) << UInt64(8 * shift)
            }
            state[lane] ^= value
        }
    }

    private static func squeezeBlock(from state: [UInt64], rate: Int) -> [UInt8] {
        var output = [UInt8](repeating: 0, count: rate)
        for lane in 0 ..< rate / 8 {
            let value = state[lane]
            for shift in 0 ..< 8 {
                output[(lane * 8) + shift] = UInt8((value >> UInt64(8 * shift)) & 0xFF)
            }
        }
        return output
    }

    private static func permute(_ state: inout [UInt64]) {
        for roundConstant in roundConstants {
            var c = [UInt64](repeating: 0, count: 5)
            var d = [UInt64](repeating: 0, count: 5)

            for x in 0 ..< 5 {
                c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20]
            }

            for x in 0 ..< 5 {
                d[x] = c[(x + 4) % 5] ^ rotateLeft(c[(x + 1) % 5], by: 1)
            }

            for x in 0 ..< 5 {
                for y in stride(from: 0, to: 25, by: 5) {
                    state[x + y] ^= d[x]
                }
            }

            var b = [UInt64](repeating: 0, count: 25)
            for x in 0 ..< 5 {
                for y in 0 ..< 5 {
                    let index = x + (5 * y)
                    let rotated = rotateLeft(state[index], by: rotationOffsets[index])
                    let targetX = y
                    let targetY = (2 * x + 3 * y) % 5
                    b[targetX + (5 * targetY)] = rotated
                }
            }

            for x in 0 ..< 5 {
                for y in 0 ..< 5 {
                    let index = x + (5 * y)
                    state[index] = b[index] ^ ((~b[((x + 1) % 5) + (5 * y)]) & b[((x + 2) % 5) + (5 * y)])
                }
            }

            state[0] ^= roundConstant
        }
    }

    private static func rotateLeft(_ value: UInt64, by amount: UInt64) -> UInt64 {
        if amount == 0 {
            return value
        }
        return (value << amount) | (value >> (64 - amount))
    }
}
