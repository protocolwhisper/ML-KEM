#if canImport(Metal)
import Foundation
import Metal

final class MetalPolynomialEngine: PolynomialEngine {
    let name = "metal"

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let nttPipeline: MTLComputePipelineState
    private let inverseNTTPipeline: MTLComputePipelineState
    private let scalePipeline: MTLComputePipelineState
    private let pointwisePipeline: MTLComputePipelineState
    private let zetaBuffer: MTLBuffer
    private let gammaBuffer: MTLBuffer

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue()
        else {
            throw MLKEMError.metalUnavailable
        }

        self.device = device
        self.commandQueue = commandQueue

        guard let resourceURL = Bundle.module.url(forResource: "MLKEM", withExtension: "metal") else {
            throw MLKEMError.metalCompilationFailed("Missing bundled MLKEM.metal shader resource.")
        }

        let source = try String(contentsOf: resourceURL, encoding: .utf8)

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source, options: nil)
        } catch {
            throw MLKEMError.metalCompilationFailed(String(describing: error))
        }

        do {
            nttPipeline = try Self.makePipeline(named: "ntt_stage", library: library, device: device)
            inverseNTTPipeline = try Self.makePipeline(named: "intt_stage", library: library, device: device)
            scalePipeline = try Self.makePipeline(named: "scale_polynomials", library: library, device: device)
            pointwisePipeline = try Self.makePipeline(named: "pointwise_accumulate", library: library, device: device)
        } catch {
            throw error
        }

        zetaBuffer = try Self.makeBuffer(device: device, values: standardZetas)
        gammaBuffer = try Self.makeBuffer(device: device, values: pointwiseGammas)
    }

    func forward(_ polys: inout [Polynomial]) throws {
        try transform(&polys, inverse: false)
    }

    func inverse(_ polys: inout [Polynomial]) throws {
        try transform(&polys, inverse: true)
    }

    func pointwiseAccumulate(lhs: [Polynomial], rhs: [Polynomial]) throws -> Polynomial {
        precondition(lhs.count == rhs.count, "Pointwise accumulation requires equal vector lengths.")

        let lhsFlat = lhs.flatMap { $0.coeffs.map(Int32.init) }
        let rhsFlat = rhs.flatMap { $0.coeffs.map(Int32.init) }
        let lhsBuffer = try Self.makeBuffer(device: device, values: lhsFlat)
        let rhsBuffer = try Self.makeBuffer(device: device, values: rhsFlat)
        let outputBuffer = try Self.makeEmptyBuffer(device: device, valueCount: MLKEMParameters.n, valueType: Int32.self)

        var termCount = Int32(lhs.count)
        try run(
            pipeline: pointwisePipeline,
            threadCount: 128
        ) { encoder in
            encoder.setBuffer(lhsBuffer, offset: 0, index: 0)
            encoder.setBuffer(rhsBuffer, offset: 0, index: 1)
            encoder.setBuffer(outputBuffer, offset: 0, index: 2)
            encoder.setBytes(&termCount, length: MemoryLayout<Int32>.stride, index: 3)
            encoder.setBuffer(gammaBuffer, offset: 0, index: 4)
        }

        let output = outputBuffer.contents().bindMemory(to: Int32.self, capacity: MLKEMParameters.n)
        let coefficients = (0 ..< MLKEMParameters.n).map { Int16(modQ(output[$0])) }
        return Polynomial(coefficients)
    }

    private func transform(_ polys: inout [Polynomial], inverse: Bool) throws {
        guard !polys.isEmpty else {
            return
        }

        let flatCoefficients = polys.flatMap { $0.coeffs.map(Int32.init) }
        let coefficientBuffer = try Self.makeBuffer(device: device, values: flatCoefficients)
        let stageLengths = inverse ? [2, 4, 8, 16, 32, 64, 128] : [128, 64, 32, 16, 8, 4, 2]
        let stageBases = inverse ? [127, 63, 31, 15, 7, 3, 1] : [1, 2, 4, 8, 16, 32, 64]
        var polyCount = Int32(polys.count)

        for (lengthValue, stageBaseValue) in zip(stageLengths, stageBases) {
            var length = Int32(lengthValue)
            var stageBase = Int32(stageBaseValue)

            try run(
                pipeline: inverse ? inverseNTTPipeline : nttPipeline,
                threadCount: polys.count * 128
            ) { encoder in
                encoder.setBuffer(coefficientBuffer, offset: 0, index: 0)
                encoder.setBytes(&length, length: MemoryLayout<Int32>.stride, index: 1)
                encoder.setBytes(&stageBase, length: MemoryLayout<Int32>.stride, index: 2)
                encoder.setBytes(&polyCount, length: MemoryLayout<Int32>.stride, index: 3)
                encoder.setBuffer(zetaBuffer, offset: 0, index: 4)
            }
        }

        if inverse {
            var factor = inverseNTTScale
            var valueCount = Int32(polys.count * MLKEMParameters.n)
            try run(
                pipeline: scalePipeline,
                threadCount: Int(valueCount)
            ) { encoder in
                encoder.setBuffer(coefficientBuffer, offset: 0, index: 0)
                encoder.setBytes(&factor, length: MemoryLayout<Int32>.stride, index: 1)
                encoder.setBytes(&valueCount, length: MemoryLayout<Int32>.stride, index: 2)
            }
        }

        let output = coefficientBuffer.contents().bindMemory(to: Int32.self, capacity: polys.count * MLKEMParameters.n)
        for polyIndex in polys.indices {
            let start = polyIndex * MLKEMParameters.n
            let end = start + MLKEMParameters.n
            polys[polyIndex] = Polynomial((start ..< end).map { Int16(modQ(output[$0])) })
        }
    }

    private func run(
        pipeline: MTLComputePipelineState,
        threadCount: Int,
        encode: (MTLComputeCommandEncoder) -> Void
    ) throws {
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder()
        else {
            throw MLKEMError.metalExecutionFailed("Unable to allocate Metal command resources.")
        }

        encoder.setComputePipelineState(pipeline)
        encode(encoder)

        let threadgroupWidth = max(1, min(pipeline.threadExecutionWidth, threadCount))
        let threadsPerGrid = MTLSize(width: threadCount, height: 1, depth: 1)
        let threadsPerThreadgroup = MTLSize(width: threadgroupWidth, height: 1, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if let error = commandBuffer.error {
            throw MLKEMError.metalExecutionFailed(String(describing: error))
        }
    }

    private static func makePipeline(
        named functionName: String,
        library: MTLLibrary,
        device: MTLDevice
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: functionName) else {
            throw MLKEMError.metalCompilationFailed("Missing compute function \(functionName).")
        }
        do {
            return try device.makeComputePipelineState(function: function)
        } catch {
            throw MLKEMError.metalCompilationFailed(String(describing: error))
        }
    }

    private static func makeBuffer<T>(
        device: MTLDevice,
        values: [T]
    ) throws -> MTLBuffer {
        guard let buffer = values.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }) else {
            throw MLKEMError.metalExecutionFailed("Unable to allocate Metal buffer.")
        }
        return buffer
    }

    private static func makeEmptyBuffer<T>(
        device: MTLDevice,
        valueCount: Int,
        valueType: T.Type
    ) throws -> MTLBuffer {
        let length = valueCount * MemoryLayout<T>.stride
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw MLKEMError.metalExecutionFailed("Unable to allocate Metal output buffer.")
        }
        return buffer
    }
}
#endif
