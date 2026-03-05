import CoreML
import Foundation

public final class CoreMLGemmaKVEngine: UnloadableInferenceEngine, StreamingInferenceEngine, @unchecked Sendable {
    private let config: CoreMLBackendConfig
    private let tokenizer: Tokenizer
    private let sampler = TopPSampler()
    private let runner: CoreMLKVModelRunner

    public init(config: CoreMLBackendConfig) {
        self.config = config
        self.tokenizer = ByteFallbackTokenizer(eosTokenID: config.kvEOSID, bosTokenID: config.kvBOSID)
        self.runner = CoreMLKVModelRunner(config: config)
    }

    public func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        try await generateStream(request) { _ in }
    }

    public func generateStream(
        _ request: GenerationRequest,
        onToken: @Sendable @escaping (String) async -> Void
    ) async throws -> GenerationResult {
        var promptTokenIDs = tokenizer.encode(request.prompt)
        if promptTokenIDs.isEmpty {
            promptTokenIDs = [config.kvBOSID]
        }

        var session = KVCacheSession(promptTokenIDs: promptTokenIDs, bosTokenID: config.kvBOSID)
        var generatedTokenIDs: [Int] = []
        var text = ""
        var finishReason = "length"

        for _ in 0..<request.maxTokens {
            let inputTokenIDs = session.nextInputTokenIDs()
            let positionIDs = session.positionIDs(forInputCount: inputTokenIDs.count)

            let logits = try await runner.predict(
                inputTokenIDs: inputTokenIDs,
                positionIDs: positionIDs,
                useCache: session.hasCache
            )

            let nextTokenID = sampler.sample(logits: logits, temperature: request.temperature, topP: request.topP)
            if nextTokenID == config.kvEOSID {
                finishReason = "stop"
                break
            }

            generatedTokenIDs.append(nextTokenID)
            session.appendGeneratedToken(nextTokenID)

            let piece = tokenizer.decode([nextTokenID])
            if !piece.isEmpty {
                text += piece
                if let trimmed = trimByStopSequence(text, stop: request.stop) {
                    text = trimmed
                    finishReason = "stop"
                    break
                }
                await onToken(piece)
            }
        }

        return GenerationResult(
            text: text,
            promptTokens: promptTokenIDs.count,
            completionTokens: generatedTokenIDs.count,
            finishReason: finishReason
        )
    }

    public func unloadModel() {
        runner.unload()
    }

    private func trimByStopSequence(_ text: String, stop: [String]) -> String? {
        guard !stop.isEmpty else { return nil }
        var bestIndex: String.Index?

        for marker in stop where !marker.isEmpty {
            if let range = text.range(of: marker), (bestIndex == nil || range.lowerBound < bestIndex!) {
                bestIndex = range.lowerBound
            }
        }

        guard let bestIndex else { return nil }
        return String(text[..<bestIndex])
    }
}

public protocol Tokenizer: Sendable {
    func encode(_ text: String) -> [Int]
    func decode(_ tokenIDs: [Int]) -> String
}

public struct ByteFallbackTokenizer: Tokenizer {
    private let eosTokenID: Int
    private let bosTokenID: Int
    private let byteTokenOffset: Int

    public init(eosTokenID: Int, bosTokenID: Int, byteTokenOffset: Int = 10) {
        self.eosTokenID = eosTokenID
        self.bosTokenID = bosTokenID
        self.byteTokenOffset = byteTokenOffset
    }

    public func encode(_ text: String) -> [Int] {
        if text.isEmpty { return [bosTokenID] }
        return text.utf8.map { Int($0) + byteTokenOffset }
    }

    public func decode(_ tokenIDs: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIDs.count)

        for id in tokenIDs {
            if id == eosTokenID || id == bosTokenID {
                continue
            }
            let value = id - byteTokenOffset
            if value >= 0, value <= 255 {
                bytes.append(UInt8(value))
            }
        }

        return String(decoding: bytes, as: UTF8.self)
    }
}

public struct KVCacheSession: Sendable {
    private let promptTokenIDs: [Int]
    private let bosTokenID: Int
    private var primed = false
    private(set) var generatedTokenIDs: [Int] = []

    public init(promptTokenIDs: [Int], bosTokenID: Int) {
        self.promptTokenIDs = promptTokenIDs
        self.bosTokenID = bosTokenID
    }

    public var hasCache: Bool {
        primed
    }

    public mutating func nextInputTokenIDs() -> [Int] {
        if !primed {
            primed = true
            return promptTokenIDs.isEmpty ? [bosTokenID] : promptTokenIDs
        }

        if let last = generatedTokenIDs.last {
            return [last]
        }
        if let lastPrompt = promptTokenIDs.last {
            return [lastPrompt]
        }
        return [bosTokenID]
    }

    public func positionIDs(forInputCount inputCount: Int) -> [Int] {
        if !primed {
            return Array(0..<inputCount)
        }

        if generatedTokenIDs.isEmpty {
            let start = max(0, promptTokenIDs.count - inputCount)
            return Array(start..<(start + inputCount))
        }

        let lastPosition = promptTokenIDs.count + generatedTokenIDs.count - 1
        return [lastPosition]
    }

    public mutating func appendGeneratedToken(_ tokenID: Int) {
        generatedTokenIDs.append(tokenID)
    }
}

public struct TopPSampler: Sendable {
    public init() {}

    public func sample(logits: [Float], temperature: Double, topP: Double) -> Int {
        guard !logits.isEmpty else { return 0 }
        if temperature <= 0.0001 {
            return argmax(logits)
        }

        let scaled = logits.map { $0 / Float(temperature) }
        let probabilities = softmax(scaled)
        let filtered = topPFilter(probabilities: probabilities, topP: topP)
        return randomSample(probabilities: filtered)
    }

    private func argmax(_ values: [Float]) -> Int {
        var bestIndex = 0
        var bestValue = values[0]
        for idx in 1..<values.count where values[idx] > bestValue {
            bestValue = values[idx]
            bestIndex = idx
        }
        return bestIndex
    }

    private func softmax(_ values: [Float]) -> [Float] {
        let maxLogit = values.max() ?? 0
        var exps = values.map { Foundation.expf($0 - maxLogit) }
        let sum = exps.reduce(0, +)
        guard sum > 0 else {
            return Array(repeating: 1.0 / Float(values.count), count: values.count)
        }
        for i in exps.indices {
            exps[i] /= sum
        }
        return exps
    }

    private func topPFilter(probabilities: [Float], topP: Double) -> [Float] {
        let p = min(max(topP, 0.0), 1.0)
        if p <= 0 || p >= 1 {
            return probabilities
        }

        let ranked = probabilities.enumerated().sorted { $0.element > $1.element }
        var cumulative: Double = 0
        var kept: Set<Int> = []

        for entry in ranked {
            kept.insert(entry.offset)
            cumulative += Double(entry.element)
            if cumulative >= p {
                break
            }
        }

        var output = Array(repeating: Float(0), count: probabilities.count)
        var sum: Float = 0
        for idx in kept {
            output[idx] = probabilities[idx]
            sum += probabilities[idx]
        }

        if sum > 0 {
            for i in output.indices {
                output[i] /= sum
            }
            return output
        }

        return probabilities
    }

    private func randomSample(probabilities: [Float]) -> Int {
        let r = Float.random(in: 0..<1)
        var cumulative: Float = 0

        for (idx, p) in probabilities.enumerated() {
            cumulative += p
            if r <= cumulative {
                return idx
            }
        }

        return max(0, probabilities.count - 1)
    }
}

public final class CoreMLKVModelRunner: @unchecked Sendable {
    private let config: CoreMLBackendConfig
    private let modelLock = NSLock()
    private var model: MLModel?
    private var didValidateModelIO = false

    public init(config: CoreMLBackendConfig) {
        self.config = config
    }

    public func predict(inputTokenIDs: [Int], positionIDs: [Int], useCache: Bool) async throws -> [Float] {
        let model = try loadModelIfNeeded()

        var inputs: [String: Any] = [
            config.kvInputIDsFeature: try makeInt32Array(inputTokenIDs)
        ]
        if let positionFeature = config.kvPositionIDsFeature {
            inputs[positionFeature] = try makeInt32Array(positionIDs)
        }
        if let useCacheFeature = config.kvUseCacheFeature {
            inputs[useCacheFeature] = NSNumber(value: useCache)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let prediction = try await model.prediction(from: provider)

        guard let logitsArray = prediction.featureValue(for: config.kvLogitsFeature)?.multiArrayValue else {
            throw ServerError.internalError("KV logits feature \(config.kvLogitsFeature) not found or not MLMultiArray")
        }

        return try extractLastTokenLogits(from: logitsArray)
    }

    public func unload() {
        modelLock.lock()
        defer { modelLock.unlock() }
        model = nil
    }

    private func loadModelIfNeeded() throws -> MLModel {
        modelLock.lock()
        defer { modelLock.unlock() }

        if let model {
            return model
        }

        guard let modelPath = config.modelPath else {
            throw ServerError.invalidArgument("CoreML modelPath is not resolved")
        }

        let runtimeConfig = MLModelConfiguration()
        runtimeConfig.computeUnits = .cpuAndNeuralEngine
        runtimeConfig.allowLowPrecisionAccumulationOnGPU = true

        let loaded = try MLModel(contentsOf: URL(fileURLWithPath: modelPath), configuration: runtimeConfig)
        try validateModelIO(loaded)
        model = loaded
        return loaded
    }

    private func validateModelIO(_ model: MLModel) throws {
        if didValidateModelIO {
            return
        }

        let inputs = Set(model.modelDescription.inputDescriptionsByName.keys)
        let outputs = Set(model.modelDescription.outputDescriptionsByName.keys)

        guard inputs.contains(config.kvInputIDsFeature) else {
            let joinedInputs = inputs.sorted().joined(separator: ", ")
            if inputs.contains("hidden_states"), outputs.contains("argmax_idx") {
                throw ServerError.invalidArgument(
                    """
                    Selected model does not expose `\(config.kvInputIDsFeature)` input.
                    Detected lm_head-style inputs: [\(joinedInputs)].
                    This looks like an ANEMLL split model; pass the model root directory (with meta.yaml) so ane-llm can auto-wire embeddings/ffn/lm_head.
                    """
                )
            }
            throw ServerError.invalidArgument(
                "KV model input feature `\(config.kvInputIDsFeature)` not found. available inputs: [\(joinedInputs)]"
            )
        }

        guard outputs.contains(config.kvLogitsFeature) else {
            let joinedOutputs = outputs.sorted().joined(separator: ", ")
            throw ServerError.invalidArgument(
                "KV model output feature `\(config.kvLogitsFeature)` not found. available outputs: [\(joinedOutputs)]"
            )
        }

        didValidateModelIO = true
    }

    private func makeInt32Array(_ values: [Int]) throws -> MLMultiArray {
        let shape: [NSNumber] = [1, NSNumber(value: values.count)]
        let array = try MLMultiArray(shape: shape, dataType: .int32)
        for (index, value) in values.enumerated() {
            array[[0, NSNumber(value: index)]] = NSNumber(value: Int32(value))
        }
        return array
    }

    private func extractLastTokenLogits(from array: MLMultiArray) throws -> [Float] {
        let dims = array.shape.map { $0.intValue }
        if dims.isEmpty {
            throw ServerError.internalError("KV logits tensor has empty shape")
        }

        let vocabSize: Int
        let offset: Int

        switch dims.count {
        case 1:
            vocabSize = dims[0]
            offset = 0
        case 2:
            // [seq, vocab]
            let seq = dims[0]
            vocabSize = dims[1]
            offset = (seq - 1) * vocabSize
        case 3:
            // [batch, seq, vocab], use batch index 0.
            let seq = dims[1]
            vocabSize = dims[2]
            offset = (seq - 1) * vocabSize
        default:
            throw ServerError.internalError("Unsupported logits rank: \(dims.count)")
        }

        guard vocabSize > 0 else {
            throw ServerError.internalError("Invalid logits vocab size: \(vocabSize)")
        }

        var logits = Array(repeating: Float(0), count: vocabSize)
        for i in 0..<vocabSize {
            logits[i] = array[offset + i].floatValue
        }

        return logits
    }
}
