import CoreML
import Foundation

@available(macOS 15.0, *)
public final class CoreMLANEMLLSplitEngine: UnloadableInferenceEngine, StreamingInferenceEngine, @unchecked Sendable {
    private let config: CoreMLBackendConfig
    private let layout: ANEMLLSplitModelLayout
    private let sampler = TopPSampler()
    private let modelLock = NSLock()
    private let generationGate = AsyncExclusiveGate()

    private var runtime: Runtime?
    private let debugEnabled = ProcessInfo.processInfo.environment["ANE_DEBUG"] == "1"
    private let defaultStopSequences = ["<end_of_turn>", "<|eot_id|>", "<|endoftext|>"]

    public init(config: CoreMLBackendConfig, layout: ANEMLLSplitModelLayout) {
        self.config = config
        self.layout = layout
    }

    public func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        try await generateStream(request) { _ in }
    }

    public func generateStream(
        _ request: GenerationRequest,
        onToken: @Sendable @escaping (String) async -> Void
    ) async throws -> GenerationResult {
        let t0 = Date()
        debug("request.start prompt_chars=\(request.prompt.count) max_tokens=\(request.maxTokens)")
        await generationGate.enter()
        defer {
            Task {
                await generationGate.leave()
            }
        }

        debug("runtime.load.begin")
        let runtime = try loadRuntimeIfNeeded()
        debug("runtime.load.end elapsed_ms=\(msSince(t0))")

        let tTok = Date()
        debug("tokenizer.encode.begin")
        var promptTokenIDs = try runtime.tokenizer.encode(request.prompt, addSpecialTokens: true)
        debug("tokenizer.encode.end elapsed_ms=\(msSince(tTok)) prompt_tokens=\(promptTokenIDs.count)")
        if promptTokenIDs.isEmpty {
            promptTokenIDs = [runtime.bosTokenID ?? config.kvBOSID]
        }

        if promptTokenIDs.count >= layout.contextLength {
            let keep = max(1, layout.contextLength - 1)
            promptTokenIDs = Array(promptTokenIDs.suffix(keep))
        }

        let state = runtime.ffnModels.first?.makeState() ?? {
            fatalError("ANEMLL runtime has no FFN models")
        }()
        let promptTokens = promptTokenIDs.count

        let tPrefill = Date()
        debug("prefill.begin prompt_tokens=\(promptTokens)")
        let stepInput = try StepInputBuffers(contextLength: layout.contextLength)
        var currentPosition = 0
        var lastHidden: MLMultiArray?

        for (idx, tokenID) in promptTokenIDs.enumerated() {
            lastHidden = try await runStep(
                tokenID: tokenID,
                position: currentPosition,
                state: state,
                stepInput: stepInput,
                runtime: runtime
            )
            currentPosition += 1
            if idx == 0 || idx == promptTokens - 1 || (idx + 1) % 8 == 0 {
                debug("prefill.progress step=\(idx + 1)/\(promptTokens) elapsed_ms=\(msSince(tPrefill))")
            }
        }
        debug("prefill.end elapsed_ms=\(msSince(tPrefill))")

        guard let initialHidden = lastHidden else {
            throw ServerError.internalError("ANEMLL prefill produced no hidden states")
        }

        var hidden = initialHidden
        var generatedTokenIDs: [Int] = []
        var emittedText = ""
        var finishReason = "length"
        let effectiveStopSequences = mergeStopSequences(requestStop: request.stop, defaults: runtime.defaultStopSequences)

        let tGen = Date()
        debug("decode.begin")
        for _ in 0..<request.maxTokens {
            let nextTokenID = try await predictNextTokenID(
                hidden: hidden,
                runtime: runtime,
                temperature: request.temperature,
                topP: request.topP
            )

            if runtime.eosTokenIDs.contains(nextTokenID) {
                finishReason = "stop"
                break
            }
            if runtime.stopTokenIDs.contains(nextTokenID) {
                finishReason = "stop"
                break
            }

            generatedTokenIDs.append(nextTokenID)
            let decoded = try runtime.tokenizer.decode(generatedTokenIDs, skipSpecialTokens: true)
            let candidate = decoded

            if let trimmed = trimByStopSequence(candidate, stop: effectiveStopSequences) {
                let delta = deltaText(from: emittedText, to: trimmed)
                if !delta.isEmpty {
                    await onToken(delta)
                }
                emittedText = trimmed
                finishReason = "stop"
                break
            }

            let delta = deltaText(from: emittedText, to: candidate)
            if !delta.isEmpty {
                await onToken(delta)
            }
            emittedText = candidate

            guard currentPosition < layout.contextLength else {
                finishReason = "length"
                break
            }

            hidden = try await runStep(
                tokenID: nextTokenID,
                position: currentPosition,
                state: state,
                stepInput: stepInput,
                runtime: runtime
            )
            currentPosition += 1
        }
        debug("decode.end elapsed_ms=\(msSince(tGen)) generated=\(generatedTokenIDs.count) finish=\(finishReason)")
        debug("request.end total_elapsed_ms=\(msSince(t0))")

        return GenerationResult(
            text: emittedText,
            promptTokens: promptTokens,
            completionTokens: generatedTokenIDs.count,
            finishReason: finishReason
        )
    }

    public func unloadModel() {
        modelLock.lock()
        defer { modelLock.unlock() }
        runtime?.tokenizer.shutdown()
        runtime = nil
    }

    private func loadRuntimeIfNeeded() throws -> Runtime {
        modelLock.lock()
        defer { modelLock.unlock() }

        if let runtime {
            return runtime
        }

        let modelConfig = MLModelConfiguration()
        modelConfig.computeUnits = .cpuAndNeuralEngine
        modelConfig.allowLowPrecisionAccumulationOnGPU = true

        let tModels = Date()
        debug("coreml.load.embeddings.begin")
        let embeddingsModel = try MLModel(contentsOf: URL(fileURLWithPath: layout.embeddingsPath), configuration: modelConfig)
        debug("coreml.load.embeddings.end elapsed_ms=\(msSince(tModels))")
        var ffnModels: [MLModel] = []
        ffnModels.reserveCapacity(max(1, layout.ffnPaths.count))
        for (idx, path) in layout.ffnPaths.enumerated() {
            let tFFN = Date()
            debug("coreml.load.ffn[\(idx)].begin")
            let model = try MLModel(contentsOf: URL(fileURLWithPath: path), configuration: modelConfig)
            ffnModels.append(model)
            debug("coreml.load.ffn[\(idx)].end elapsed_ms=\(msSince(tFFN))")
        }
        let tLM = Date()
        debug("coreml.load.lm_head.begin")
        let lmHeadModel = try MLModel(contentsOf: URL(fileURLWithPath: layout.lmHeadPath), configuration: modelConfig)
        debug("coreml.load.lm_head.end elapsed_ms=\(msSince(tLM))")

        let tTok = Date()
        debug("tokenizer.init.begin path=\(layout.rootPath)")
        let tokenizer = PythonTokenizerBridge(modelPath: layout.rootPath)
        let special = try tokenizer.specialTokenIDs()
        debug("tokenizer.init.end elapsed_ms=\(msSince(tTok)) eos_count=\(special.eos.count)")
        let eosIDs = special.eos.isEmpty ? [config.kvEOSID] : special.eos
        let bosID = special.bos ?? config.kvBOSID
        let vocabSize = (try? tokenizer.vocabSize()) ?? nil
        if let vocabSize {
            debug("tokenizer.vocab_size=\(vocabSize)")
        }
        var stopTokenIDs: Set<Int> = []
        for marker in defaultStopSequences {
            if let tokenID = (try? tokenizer.tokenID(forToken: marker)) ?? nil {
                stopTokenIDs.insert(tokenID)
            }
        }
        debug("tokenizer.stop_tokens.count=\(stopTokenIDs.count)")

        let runtime = Runtime(
            embeddingsModel: embeddingsModel,
            ffnModels: ffnModels,
            lmHeadModel: lmHeadModel,
            tokenizer: tokenizer,
            eosTokenIDs: eosIDs,
            bosTokenID: bosID,
            stopTokenIDs: stopTokenIDs,
            defaultStopSequences: defaultStopSequences,
            vocabSize: vocabSize
        )
        self.runtime = runtime
        return runtime
    }

    private func debug(_ message: String) {
        guard debugEnabled else { return }
        fputs("[anemll] \(message)\n", stderr)
    }

    private func msSince(_ date: Date) -> Int {
        Int(Date().timeIntervalSince(date) * 1_000)
    }

    private func runStep(
        tokenID: Int,
        position: Int,
        state: MLState,
        stepInput: StepInputBuffers,
        runtime: Runtime
    ) async throws -> MLMultiArray {
        let shouldTraceStep = debugEnabled && (position < 3 || position % 16 == 0)
        let tStep = Date()
        if shouldTraceStep {
            debug("step.begin pos=\(position) token=\(tokenID)")
        }
        stepInput.setToken(tokenID)
        stepInput.setPosition(position)

        let tEmb = Date()
        if shouldTraceStep {
            debug("step.embeddings.begin pos=\(position)")
        }
        let embedProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": stepInput.inputIDs,
        ])
        let embedPrediction = try await runtime.embeddingsModel.prediction(from: embedProvider)
        if shouldTraceStep {
            debug("step.embeddings.end pos=\(position) elapsed_ms=\(msSince(tEmb))")
        }
        guard let hiddenStates = embedPrediction.featureValue(for: "hidden_states")?.multiArrayValue else {
            throw ServerError.internalError("ANEMLL embeddings output hidden_states is missing")
        }

        let tFFN = Date()
        if shouldTraceStep {
            debug("step.ffn.begin pos=\(position)")
        }
        let ffnProvider = try MLDictionaryFeatureProvider(dictionary: [
            "hidden_states": hiddenStates,
            "position_ids": stepInput.positionIDs,
            "causal_mask": stepInput.causalMask,
            "current_pos": stepInput.currentPos,
        ])

        var hidden = hiddenStates
        for (idx, model) in runtime.ffnModels.enumerated() {
            let ffnPrediction = try await model.prediction(from: ffnProviderWithHidden(ffnProvider, hiddenStates: hidden), using: state)
            guard let outputHiddenStates = ffnPrediction.featureValue(for: "output_hidden_states")?.multiArrayValue else {
                throw ServerError.internalError("ANEMLL FFN output output_hidden_states is missing for chunk \(idx)")
            }
            hidden = outputHiddenStates
        }
        if shouldTraceStep {
            debug("step.ffn.end pos=\(position) elapsed_ms=\(msSince(tFFN)) chunks=\(runtime.ffnModels.count)")
            debug("step.end pos=\(position) elapsed_ms=\(msSince(tStep))")
        }
        return hidden
    }

    private func predictNextTokenID(
        hidden: MLMultiArray,
        runtime: Runtime,
        temperature: Double,
        topP: Double
    ) async throws -> Int {
        let lmProvider = try MLDictionaryFeatureProvider(dictionary: [
            "hidden_states": hidden,
        ])
        let prediction = try await runtime.lmHeadModel.prediction(from: lmProvider)

        if let tokenID = parseArgmaxTokenID(from: prediction) {
            return tokenID
        }

        // Fallback for non-argmax lm_head models.
        if let logitsArray = extractLogitsArray(from: prediction) {
            let logits = try extractLogits(from: logitsArray)
            return sampler.sample(logits: clipToVocabIfNeeded(logits: logits, runtime: runtime), temperature: temperature, topP: topP)
        }

        if let chunked = try extractConcatenatedChunkedLogits(from: prediction) {
            return sampler.sample(logits: clipToVocabIfNeeded(logits: chunked, runtime: runtime), temperature: temperature, topP: topP)
        }

        let outputDesc = prediction.featureNames.sorted().map { name in
            if let array = prediction.featureValue(for: name)?.multiArrayValue {
                return "\(name):\(array.dataType.rawValue)x\(array.count)"
            }
            return name
        }.joined(separator: ", ")
        throw ServerError.internalError("ANEMLL lm_head output is unsupported (missing argmax/logits). outputs=[\(outputDesc)]")
    }

    private func parseArgmaxTokenID(from prediction: MLFeatureProvider) -> Int? {
        if
            let argmaxIdx = prediction.featureValue(for: "argmax_idx")?.multiArrayValue,
            let argmaxVal = prediction.featureValue(for: "argmax_val")?.multiArrayValue
        {
            return mapArgmaxChunkedToken(argmaxIdx: argmaxIdx, argmaxVal: argmaxVal)
        }

        let names = prediction.featureNames.map { $0.lowercased() }
        var idxCandidateName: String?
        var valCandidateName: String?
        var intArrays: [(String, MLMultiArray)] = []
        var floatArrays: [(String, MLMultiArray)] = []

        for name in prediction.featureNames {
            guard let array = prediction.featureValue(for: name)?.multiArrayValue else { continue }
            let lower = name.lowercased()
            if array.dataType == .int32 {
                intArrays.append((name, array))
                if idxCandidateName == nil, lower.contains("argmax"), (lower.contains("idx") || lower.contains("index") || lower.contains("id")) {
                    idxCandidateName = name
                }
                if idxCandidateName == nil, lower == "argmax" || lower == "next_token" || lower == "token_id" {
                    idxCandidateName = name
                }
            } else if array.dataType == .float16 || array.dataType == .float32 || array.dataType == .double {
                floatArrays.append((name, array))
                if valCandidateName == nil, lower.contains("argmax"), (lower.contains("val") || lower.contains("value") || lower.contains("score")) {
                    valCandidateName = name
                }
            }
        }

        if let idxName = idxCandidateName, let idxArray = prediction.featureValue(for: idxName)?.multiArrayValue {
            if let valName = valCandidateName, let valArray = prediction.featureValue(for: valName)?.multiArrayValue {
                return mapArgmaxChunkedToken(argmaxIdx: idxArray, argmaxVal: valArray)
            }
            // Some models return direct argmax token only.
            if idxArray.count > 0 {
                return max(0, idxArray[0].intValue)
            }
        }

        if intArrays.count == 1, floatArrays.count == 1 {
            let idxArray = intArrays[0].1
            let valArray = floatArrays[0].1
            if idxArray.count == valArray.count, idxArray.count > 0 {
                return mapArgmaxChunkedToken(argmaxIdx: idxArray, argmaxVal: valArray)
            }
        }

        // If model produced a single integer token output, accept it.
        if intArrays.count == 1, intArrays[0].1.count > 0, !names.contains(where: { $0.contains("logits") }) {
            return max(0, intArrays[0].1[0].intValue)
        }

        return nil
    }

    private func extractLogitsArray(from prediction: MLFeatureProvider) -> MLMultiArray? {
        let directNames = [config.kvLogitsFeature, "logits", "output_logits"]
        for name in directNames {
            if let arr = prediction.featureValue(for: name)?.multiArrayValue {
                return arr
            }
        }
        return nil
    }

    private func extractConcatenatedChunkedLogits(from prediction: MLFeatureProvider) throws -> [Float]? {
        let names = prediction.featureNames
        var chunks: [(Int, MLMultiArray)] = []
        let regex = try NSRegularExpression(pattern: #"^logits([0-9]+)$"#)
        for name in names {
            let range = NSRange(location: 0, length: (name as NSString).length)
            if let match = regex.firstMatch(in: name, range: range), match.numberOfRanges == 2 {
                let idxRange = match.range(at: 1)
                let idxStr = (name as NSString).substring(with: idxRange)
                guard let idx = Int(idxStr), let arr = prediction.featureValue(for: name)?.multiArrayValue else { continue }
                chunks.append((idx, arr))
            }
        }
        if chunks.isEmpty {
            return nil
        }
        chunks.sort { $0.0 < $1.0 }
        var all: [Float] = []
        for (_, arr) in chunks {
            let part = try extractLogits(from: arr)
            all.append(contentsOf: part)
        }
        return all.isEmpty ? nil : all
    }

    private func clipToVocabIfNeeded(logits: [Float], runtime: Runtime) -> [Float] {
        let maxSize = runtime.vocabSize ?? layout.vocabSize ?? logits.count
        guard maxSize > 0, logits.count > maxSize else {
            return logits
        }
        return Array(logits.prefix(maxSize))
    }

    private func ffnProviderWithHidden(_ base: MLFeatureProvider, hiddenStates: MLMultiArray) throws -> MLFeatureProvider {
        guard
            let positionIDs = base.featureValue(for: "position_ids")?.multiArrayValue,
            let causalMask = base.featureValue(for: "causal_mask")?.multiArrayValue,
            let currentPos = base.featureValue(for: "current_pos")?.multiArrayValue
        else {
            throw ServerError.internalError("FFN provider base fields missing")
        }
        return try MLDictionaryFeatureProvider(dictionary: [
            "hidden_states": hiddenStates,
            "position_ids": positionIDs,
            "causal_mask": causalMask,
            "current_pos": currentPos,
        ])
    }

    private func mapArgmaxChunkedToken(argmaxIdx: MLMultiArray, argmaxVal: MLMultiArray) -> Int {
        let count = min(argmaxIdx.count, argmaxVal.count)
        if count <= 0 {
            return config.kvEOSID
        }

        var bestChunk = 0
        var bestVal = Float.leastNonzeroMagnitude

        for i in 0..<count {
            let value = argmaxVal[i].floatValue
            if i == 0 || value > bestVal {
                bestVal = value
                bestChunk = i
            }
        }

        let localIdx = max(0, argmaxIdx[bestChunk].intValue)
        let offsets = resolveChunkOffsets(numChunks: count)
        let global = localIdx + offsets[bestChunk]
        return max(0, global)
    }

    private func resolveChunkOffsets(numChunks: Int) -> [Int] {
        guard numChunks > 0 else { return [0] }

        if let chunkSizes = layout.lmHeadChunkSizes, chunkSizes.count == numChunks, chunkSizes.allSatisfy({ $0 > 0 }) {
            return buildOffsets(fromChunkSizes: chunkSizes)
        }

        if let vocabSize = layout.vocabSize, vocabSize > 0 {
            let base = vocabSize / numChunks
            let rem = vocabSize % numChunks
            let chunkSizes = (0..<numChunks).map { idx in
                base + (idx < rem ? 1 : 0)
            }
            return buildOffsets(fromChunkSizes: chunkSizes)
        }

        // Gemma default vocab size fallback.
        let fallbackVocab = 262_144
        let base = fallbackVocab / numChunks
        let rem = fallbackVocab % numChunks
        let chunkSizes = (0..<numChunks).map { idx in
            base + (idx < rem ? 1 : 0)
        }
        return buildOffsets(fromChunkSizes: chunkSizes)
    }

    private func buildOffsets(fromChunkSizes chunkSizes: [Int]) -> [Int] {
        var offsets = Array(repeating: 0, count: chunkSizes.count)
        var running = 0
        for (idx, size) in chunkSizes.enumerated() {
            offsets[idx] = running
            running += size
        }
        return offsets
    }

    private func extractLogits(from array: MLMultiArray) throws -> [Float] {
        let dims = array.shape.map(\.intValue)
        guard !dims.isEmpty else {
            throw ServerError.internalError("ANEMLL logits tensor has empty shape")
        }

        let vocabSize: Int
        let offset: Int

        switch dims.count {
        case 1:
            vocabSize = dims[0]
            offset = 0
        case 2:
            let seq = dims[0]
            vocabSize = dims[1]
            offset = max(0, seq - 1) * vocabSize
        case 3:
            let seq = dims[1]
            vocabSize = dims[2]
            offset = max(0, seq - 1) * vocabSize
        default:
            throw ServerError.internalError("Unsupported logits rank: \(dims.count)")
        }

        var logits = Array(repeating: Float(0), count: max(1, vocabSize))
        for i in 0..<logits.count {
            logits[i] = array[offset + i].floatValue
        }
        return logits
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

    private func deltaText(from previous: String, to next: String) -> String {
        if next.hasPrefix(previous) {
            return String(next.dropFirst(previous.count))
        }
        return next
    }

    private func mergeStopSequences(requestStop: [String], defaults: [String]) -> [String] {
        var merged: [String] = []
        merged.reserveCapacity(requestStop.count + defaults.count)
        var seen = Set<String>()

        for raw in requestStop + defaults {
            let token = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if token.isEmpty || seen.contains(token) {
                continue
            }
            seen.insert(token)
            merged.append(token)
        }
        return merged
    }

    private final class Runtime: @unchecked Sendable {
        let embeddingsModel: MLModel
        let ffnModels: [MLModel]
        let lmHeadModel: MLModel
        let tokenizer: PythonTokenizerBridge
        let eosTokenIDs: Set<Int>
        let bosTokenID: Int?
        let stopTokenIDs: Set<Int>
        let defaultStopSequences: [String]
        let vocabSize: Int?

        init(
            embeddingsModel: MLModel,
            ffnModels: [MLModel],
            lmHeadModel: MLModel,
            tokenizer: PythonTokenizerBridge,
            eosTokenIDs: Set<Int>,
            bosTokenID: Int?,
            stopTokenIDs: Set<Int>,
            defaultStopSequences: [String],
            vocabSize: Int?
        ) {
            self.embeddingsModel = embeddingsModel
            self.ffnModels = ffnModels
            self.lmHeadModel = lmHeadModel
            self.tokenizer = tokenizer
            self.eosTokenIDs = eosTokenIDs
            self.bosTokenID = bosTokenID
            self.stopTokenIDs = stopTokenIDs
            self.defaultStopSequences = defaultStopSequences
            self.vocabSize = vocabSize
        }
    }

    private final class StepInputBuffers {
        let inputIDs: MLMultiArray
        let positionIDs: MLMultiArray
        let currentPos: MLMultiArray
        let causalMask: MLMultiArray

        init(contextLength: Int) throws {
            inputIDs = try MLMultiArray(shape: [1, 1], dataType: .int32)
            positionIDs = try MLMultiArray(shape: [1], dataType: .int32)
            currentPos = try MLMultiArray(shape: [1], dataType: .int32)
            causalMask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: contextLength)], dataType: .float16)

            // Initialize as fully masked: -inf.
            for i in 0..<contextLength {
                causalMask[[0, 0, 0, NSNumber(value: i)]] = NSNumber(value: -Float.infinity)
            }
        }

        func setToken(_ tokenID: Int) {
            let id = Int32(clamping: tokenID)
            inputIDs[[0, 0]] = NSNumber(value: id)
        }

        func setPosition(_ position: Int) {
            let pos = max(0, position)
            let pos32 = Int32(clamping: pos)
            positionIDs[[0]] = NSNumber(value: pos32)
            currentPos[[0]] = NSNumber(value: pos32)
            causalMask[[0, 0, 0, NSNumber(value: pos)]] = NSNumber(value: Float(0))
        }
    }
}

@available(macOS 15.0, *)
private actor AsyncExclusiveGate {
    private var locked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func enter() async {
        if !locked {
            locked = true
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func leave() {
        if waiters.isEmpty {
            locked = false
            return
        }
        let next = waiters.removeFirst()
        next.resume()
    }
}
