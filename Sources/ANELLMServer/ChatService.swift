import Foundation

public actor ChatService {
    public typealias RequestHook = @Sendable () async -> Void

    private let engine: InferenceEngine
    private let config: ServerConfig
    private let gate: RequestGate
    private let onInferenceRequest: RequestHook?

    public init(
        engine: InferenceEngine,
        config: ServerConfig,
        gate: RequestGate,
        onInferenceRequest: RequestHook? = nil
    ) {
        self.engine = engine
        self.config = config
        self.gate = gate
        self.onInferenceRequest = onInferenceRequest
    }

    public func handleHealth() -> HTTPResponse {
        struct Health: Codable {
            let status: String
            let backend: String
            let model: String
        }

        return .json(Health(status: "ok", backend: config.backend.rawValue, model: config.modelName))
    }

    public func handleModels() -> HTTPResponse {
        let model = OpenAIModelListResponse.Model(
            id: config.modelName,
            object: "model",
            created: 0,
            ownedBy: "ane-llm-local"
        )
        return .json(OpenAIModelListResponse(object: "list", data: [model]))
    }

    public func handleModelByID(_ id: String) -> HTTPResponse {
        guard id == config.modelName else {
            return .json(
                OpenAIErrorEnvelope(
                    error: .init(message: "Model not found: \(id)", type: "invalid_request_error", code: "model_not_found")
                ),
                statusCode: 404
            )
        }

        let model = OpenAIModelListResponse.Model(
            id: config.modelName,
            object: "model",
            created: 0,
            ownedBy: "ane-llm-local"
        )
        return .json(model)
    }

    public func handleChatCompletions(body: Data) async -> HTTPResponse {
        do {
            let decoder = JSONDecoder()
            let request = try decoder.decode(ChatCompletionRequest.self, from: body)
            try validate(request)

            let generationRequest = buildGenerationRequest(request)
            if request.stream == true {
                return handleStreamingChat(request: request, generationRequest: generationRequest)
            }
            return await handleNonStreamingChat(request: request, generationRequest: generationRequest)
        } catch let error as ServerError {
            return mapServerError(error)
        } catch let error as DecodingError {
            return mapServerError(.invalidRequest("Invalid JSON: \(error)"))
        } catch {
            return mapServerError(.internalError("Unexpected error: \(error.localizedDescription)"))
        }
    }

    private func buildGenerationRequest(_ request: ChatCompletionRequest) -> GenerationRequest {
        let prompt = ChatPromptBuilder.buildGemmaPrompt(from: request.messages)
        let resolvedMaxTokens = min(request.maxTokens ?? config.defaultMaxTokens, config.maxOutputTokens)
        return GenerationRequest(
            prompt: prompt,
            maxTokens: resolvedMaxTokens,
            temperature: request.temperature ?? 0.2,
            topP: request.topP ?? 0.95,
            stop: request.stop ?? []
        )
    }

    private func handleNonStreamingChat(
        request: ChatCompletionRequest,
        generationRequest: GenerationRequest
    ) async -> HTTPResponse {
        do {
            if let onInferenceRequest {
                await onInferenceRequest()
            }

            await gate.acquire()
            defer { Task { await gate.release() } }

            let result = try await withTimeout(milliseconds: config.requestTimeoutMs) {
                try await self.engine.generate(generationRequest)
            }

            let response = ChatCompletionResponse(
                id: "chatcmpl-\(UUID().uuidString)",
                object: "chat.completion",
                created: Int(Date().timeIntervalSince1970),
                model: config.modelName,
                choices: [
                    .init(
                        index: 0,
                        message: .init(role: "assistant", content: result.text),
                        finishReason: result.finishReason
                    ),
                ],
                usage: .init(
                    promptTokens: result.promptTokens,
                    completionTokens: result.completionTokens,
                    totalTokens: result.promptTokens + result.completionTokens
                )
            )

            return .json(response)
        } catch let error as ServerError {
            return mapServerError(error)
        } catch {
            return mapServerError(.internalError("Unexpected error: \(error.localizedDescription)"))
        }
    }

    private func handleStreamingChat(
        request: ChatCompletionRequest,
        generationRequest: GenerationRequest
    ) -> HTTPResponse {
        let chatID = "chatcmpl-\(UUID().uuidString)"
        let createdAt = Int(Date().timeIntervalSince1970)
        let modelName = config.modelName
        let timeoutMs = config.requestTimeoutMs
        let engine = self.engine
        let gate = self.gate
        let onInferenceRequest = self.onInferenceRequest

        let stream = AsyncStream<Data> { continuation in
            Task {
                if let onInferenceRequest {
                    await onInferenceRequest()
                }

                await gate.acquire()
                defer { Task { await gate.release() } }

                do {
                    continuation.yield(Self.sseData(for: ChatCompletionChunkResponse(
                        id: chatID,
                        object: "chat.completion.chunk",
                        created: createdAt,
                        model: modelName,
                        choices: [
                            .init(index: 0, delta: .init(role: "assistant", content: nil), finishReason: nil),
                        ]
                    )))

                    let result = try await withTimeout(milliseconds: timeoutMs) {
                        try await Self.generateWithStreamSupport(
                            engine: engine,
                            request: generationRequest,
                            onToken: { token in
                                continuation.yield(Self.sseData(for: ChatCompletionChunkResponse(
                                    id: chatID,
                                    object: "chat.completion.chunk",
                                    created: createdAt,
                                    model: modelName,
                                    choices: [
                                        .init(index: 0, delta: .init(role: nil, content: token), finishReason: nil),
                                    ]
                                )))
                            }
                        )
                    }

                    continuation.yield(Self.sseData(for: ChatCompletionChunkResponse(
                        id: chatID,
                        object: "chat.completion.chunk",
                        created: createdAt,
                        model: modelName,
                        choices: [
                            .init(index: 0, delta: .init(role: nil, content: nil), finishReason: result.finishReason),
                        ]
                    )))
                    continuation.yield(Self.sseDone())
                } catch let error as ServerError {
                    continuation.yield(Self.sseData(for: Self.errorEnvelope(for: error)))
                    continuation.yield(Self.sseDone())
                } catch {
                    continuation.yield(Self.sseData(for: Self.errorEnvelope(for: .internalError(error.localizedDescription))))
                    continuation.yield(Self.sseDone())
                }

                continuation.finish()
            }
        }

        return .sse(stream: stream)
    }

    private static func generateWithStreamSupport(
        engine: InferenceEngine,
        request: GenerationRequest,
        onToken: @Sendable @escaping (String) async -> Void
    ) async throws -> GenerationResult {
        if let streamingEngine = engine as? any StreamingInferenceEngine {
            return try await streamingEngine.generateStream(request, onToken: onToken)
        }

        let result = try await engine.generate(request)
        if !result.text.isEmpty {
            await onToken(result.text)
        }
        return result
    }

    private func validate(_ request: ChatCompletionRequest) throws {
        guard !request.messages.isEmpty else {
            throw ServerError.invalidRequest("messages must not be empty")
        }
        guard request.messages.count <= 128 else {
            throw ServerError.invalidRequest("too many messages (max 128)")
        }
        guard request.messages.allSatisfy({ !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw ServerError.invalidRequest("message content must not be empty")
        }
        let totalCharacters = request.messages.reduce(0) { $0 + $1.content.count }
        guard totalCharacters <= config.maxInputCharacters else {
            throw ServerError.invalidRequest("input too large, max characters: \(config.maxInputCharacters)")
        }
        if let maxTokens = request.maxTokens {
            guard maxTokens > 0 && maxTokens <= config.maxOutputTokens else {
                throw ServerError.invalidRequest("max_tokens must be in (0, \(config.maxOutputTokens)]")
            }
        }
        if let temperature = request.temperature {
            guard temperature >= 0.0 && temperature <= 2.0 else {
                throw ServerError.invalidRequest("temperature must be in [0, 2]")
            }
        }
        if let topP = request.topP {
            guard topP > 0.0 && topP <= 1.0 else {
                throw ServerError.invalidRequest("top_p must be in (0, 1]")
            }
        }
    }

    private func mapServerError(_ error: ServerError) -> HTTPResponse {
        .json(Self.errorEnvelope(for: error), statusCode: Self.httpStatus(for: error))
    }

    private static func httpStatus(for error: ServerError) -> Int {
        switch error {
        case .invalidArgument, .missingRequiredArgument, .invalidRequest, .unsupported:
            return 400
        case .portInUse:
            return 503
        case .timeout:
            return 408
        case .internalError:
            return 500
        }
    }

    private static func errorEnvelope(for error: ServerError) -> OpenAIErrorEnvelope {
        switch error {
        case .invalidArgument(let message):
            return .init(error: .init(message: message, type: "invalid_argument", code: "invalid_argument"))
        case .missingRequiredArgument(let message):
            return .init(error: .init(message: message, type: "invalid_argument", code: "missing_argument"))
        case .invalidRequest(let message):
            return .init(error: .init(message: message, type: "invalid_request_error", code: "invalid_request"))
        case .unsupported(let message):
            return .init(error: .init(message: message, type: "unsupported_error", code: "unsupported"))
        case .portInUse(let port):
            return .init(error: .init(message: "Port \(port) is already in use", type: "service_unavailable", code: "port_in_use"))
        case .timeout(let message):
            return .init(error: .init(message: message, type: "timeout_error", code: "timeout"))
        case .internalError(let message):
            return .init(error: .init(message: message, type: "internal_error", code: "internal"))
        }
    }

    private static func sseData<T: Encodable>(for payload: T) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let body = (try? encoder.encode(payload)) ?? Data("{}".utf8)
        let line = "data: \(String(data: body, encoding: .utf8) ?? "{}")\n\n"
        return Data(line.utf8)
    }

    private static func sseDone() -> Data {
        Data("data: [DONE]\n\n".utf8)
    }
}
