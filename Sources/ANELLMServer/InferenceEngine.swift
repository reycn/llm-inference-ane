import Foundation

public struct GenerationRequest: Sendable {
    public var prompt: String
    public var maxTokens: Int
    public var temperature: Double
    public var topP: Double
    public var stop: [String]

    public init(
        prompt: String,
        maxTokens: Int,
        temperature: Double,
        topP: Double,
        stop: [String]
    ) {
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.stop = stop
    }
}

public struct GenerationResult: Sendable {
    public var text: String
    public var promptTokens: Int
    public var completionTokens: Int
    public var finishReason: String

    public init(text: String, promptTokens: Int, completionTokens: Int, finishReason: String) {
        self.text = text
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.finishReason = finishReason
    }
}

public protocol InferenceEngine: Sendable {
    func generate(_ request: GenerationRequest) async throws -> GenerationResult
}

public protocol StreamingInferenceEngine: InferenceEngine {
    func generateStream(
        _ request: GenerationRequest,
        onToken: @Sendable @escaping (String) async -> Void
    ) async throws -> GenerationResult
}

public actor MockEchoEngine: InferenceEngine {
    public init() {}

    public func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        let promptTokenEstimate = max(1, request.prompt.split(whereSeparator: { $0.isWhitespace }).count)
        let reply = makeReply(for: request.prompt)
        let completionTokenEstimate = max(1, reply.split(whereSeparator: { $0.isWhitespace }).count)
        return GenerationResult(
            text: reply,
            promptTokens: promptTokenEstimate,
            completionTokens: completionTokenEstimate,
            finishReason: "stop"
        )
    }

    private func makeReply(for prompt: String) -> String {
        let lower = prompt.lowercased()
        if lower.contains("json object is allowed") || lower.contains("only json") || lower.contains("output json") {
            if lower.contains("title") {
                return #"{"title":"Mock Title"}"#
            }
            return #"{"ok":true}"#
        }

        let userText = extractLastUserTurn(from: prompt) ?? String(prompt.suffix(200))
        let cleaned = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty {
            return "Mock response."
        }
        return "Mock response: \(cleaned)"
    }

    private func extractLastUserTurn(from prompt: String) -> String? {
        let marker = "<start_of_turn>user"
        guard let markerRange = prompt.range(of: marker, options: .backwards) else {
            return nil
        }
        let tail = prompt[markerRange.upperBound...]
        if let endRange = tail.range(of: "<end_of_turn>") {
            return String(tail[..<endRange.lowerBound])
        }
        return String(tail)
    }
}

extension MockEchoEngine: StreamingInferenceEngine {
    public func generateStream(
        _ request: GenerationRequest,
        onToken: @Sendable @escaping (String) async -> Void
    ) async throws -> GenerationResult {
        let result = try await generate(request)
        for chunk in splitForStreaming(result.text, chunkSize: 24) {
            await onToken(chunk)
        }
        return result
    }

    private func splitForStreaming(_ text: String, chunkSize: Int) -> [String] {
        guard chunkSize > 0, !text.isEmpty else { return [text] }
        var chunks: [String] = []
        var start = text.startIndex
        while start < text.endIndex {
            let end = text.index(start, offsetBy: chunkSize, limitedBy: text.endIndex) ?? text.endIndex
            chunks.append(String(text[start..<end]))
            start = end
        }
        return chunks
    }
}
