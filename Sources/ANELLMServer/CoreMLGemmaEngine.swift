import CoreML
import Foundation

public final class CoreMLGemmaEngine: UnloadableInferenceEngine, @unchecked Sendable {
    private let config: CoreMLBackendConfig
    private let modelLock = NSLock()
    private var model: MLModel?

    public init(config: CoreMLBackendConfig) {
        self.config = config
    }

    public func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        let model = try loadModelIfNeeded()

        var inputs: [String: Any] = [
            config.inputFeature: request.prompt,
        ]
        if let maxTokensFeature = config.maxTokensFeature {
            inputs[maxTokensFeature] = request.maxTokens
        }
        if let temperatureFeature = config.temperatureFeature {
            inputs[temperatureFeature] = request.temperature
        }
        if let topPFeature = config.topPFeature {
            inputs[topPFeature] = request.topP
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let prediction = try await model.prediction(from: provider)

        guard let rawText = prediction.featureValue(for: config.outputFeature)?.stringValue else {
            throw ServerError.internalError("CoreML output feature \(config.outputFeature) is missing or not String")
        }

        let text = applyStopSequences(rawText, stop: request.stop)
        let promptTokens = estimateTokens(request.prompt)
        let completionTokens = estimateTokens(text)

        return GenerationResult(
            text: text,
            promptTokens: promptTokens,
            completionTokens: completionTokens,
            finishReason: text == rawText ? "length" : "stop"
        )
    }

    private func loadModelIfNeeded() throws -> MLModel {
        modelLock.lock()
        defer { modelLock.unlock() }

        if let model {
            return model
        }

        guard let resolvedPath = config.modelPath else {
            throw ServerError.invalidArgument("CoreML modelPath is not resolved")
        }
        let modelURL = URL(fileURLWithPath: resolvedPath)
        let runtimeConfig = MLModelConfiguration()
        runtimeConfig.computeUnits = .cpuAndNeuralEngine
        runtimeConfig.allowLowPrecisionAccumulationOnGPU = true

        let loaded = try MLModel(contentsOf: modelURL, configuration: runtimeConfig)
        model = loaded
        return loaded
    }

    public func unloadModel() {
        modelLock.lock()
        defer { modelLock.unlock() }
        model = nil
    }

    private func estimateTokens(_ text: String) -> Int {
        max(1, text.split(whereSeparator: { $0.isWhitespace }).count)
    }

    private func applyStopSequences(_ raw: String, stop: [String]) -> String {
        guard !stop.isEmpty else { return raw }
        var bestIndex: String.Index?

        for marker in stop where !marker.isEmpty {
            if let range = raw.range(of: marker), (bestIndex == nil || range.lowerBound < bestIndex!) {
                bestIndex = range.lowerBound
            }
        }

        guard let bestIndex else { return raw }
        return String(raw[..<bestIndex])
    }
}
