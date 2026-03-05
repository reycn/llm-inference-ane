import Foundation
import XCTest
@testable import ANELLMServer

private actor TestEngine: InferenceEngine {
    let delayMs: UInt64

    init(delayMs: UInt64 = 0) {
        self.delayMs = delayMs
    }

    func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        if delayMs > 0 {
            try await Task.sleep(nanoseconds: delayMs * 1_000_000)
        }
        return .init(text: "ok", promptTokens: 3, completionTokens: 1, finishReason: "stop")
    }
}

private actor SequencedEngine: InferenceEngine {
    private var sequence = 0
    private var active = 0
    private var maxActive = 0
    private let delayMs: UInt64

    init(delayMs: UInt64 = 60) {
        self.delayMs = delayMs
    }

    func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        _ = request
        sequence += 1
        let current = sequence
        active += 1
        maxActive = max(maxActive, active)
        defer { active -= 1 }

        try await Task.sleep(nanoseconds: delayMs * 1_000_000)
        return .init(text: "reply-\(current)", promptTokens: 3, completionTokens: 1, finishReason: "stop")
    }

    func stats() -> (sequence: Int, maxActive: Int) {
        (sequence, maxActive)
    }
}

private actor CaptureMaxTokensEngine: InferenceEngine {
    private(set) var capturedMaxTokens: [Int] = []

    func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        capturedMaxTokens.append(request.maxTokens)
        return .init(text: "ok", promptTokens: 1, completionTokens: 1, finishReason: "stop")
    }

    func captured() -> [Int] {
        capturedMaxTokens
    }
}

final class ChatServiceTests: XCTestCase {
    func testChatCompletionHappyPath() async throws {
        let config = ServerConfig(backend: .mock, modelName: "gemma-test", requestTimeoutMs: 10_000)
        let service = ChatService(engine: TestEngine(), config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: "gemma-test",
            messages: [.init(role: .user, content: "ping")],
            maxTokens: 8,
            temperature: 0.1,
            topP: 0.9,
            stream: false,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)

        XCTAssertEqual(response.statusCode, 200)

        let decoded = try JSONDecoder().decode(ChatCompletionResponse.self, from: response.body)
        XCTAssertEqual(decoded.model, "gemma-test")
        XCTAssertEqual(decoded.choices.first?.message.role, "assistant")
        XCTAssertEqual(decoded.choices.first?.message.content, "ok")
    }

    func testResponseModelUsesServerConfiguredModelName() async throws {
        let config = ServerConfig(backend: .mock, modelName: "gemma-from-config")
        let service = ChatService(engine: TestEngine(), config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: "client-overridden-name",
            messages: [.init(role: .user, content: "ping")],
            maxTokens: 8,
            temperature: 0.1,
            topP: 0.9,
            stream: false,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)
        let decoded = try JSONDecoder().decode(ChatCompletionResponse.self, from: response.body)

        XCTAssertEqual(decoded.model, "gemma-from-config")
    }

    func testStreamModeReturnsSSEFrames() async throws {
        let config = ServerConfig(backend: .mock)
        let service = ChatService(engine: TestEngine(), config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: nil,
            messages: [.init(role: .user, content: "ping")],
            maxTokens: nil,
            temperature: nil,
            topP: nil,
            stream: true,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.headers["Content-Type"], "text/event-stream")
        XCTAssertNotNil(response.streamBody)

        var combined = ""
        if let stream = response.streamBody {
            for await frame in stream {
                combined += String(decoding: frame, as: UTF8.self)
            }
        }

        XCTAssertTrue(combined.contains("chat.completion.chunk"))
        XCTAssertTrue(combined.contains("data: [DONE]"))
    }

    func testTimeoutMapping() async throws {
        let config = ServerConfig(backend: .mock, requestTimeoutMs: 30)
        let service = ChatService(engine: TestEngine(delayMs: 200), config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: nil,
            messages: [.init(role: .user, content: "ping")],
            maxTokens: nil,
            temperature: nil,
            topP: nil,
            stream: false,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)

        XCTAssertEqual(response.statusCode, 408)
    }

    func testConcurrentRequestsAreQueuedAndReturnedInOrder() async throws {
        let engine = SequencedEngine(delayMs: 60)
        let config = ServerConfig(backend: .mock, requestTimeoutMs: 2_000)
        let service = ChatService(engine: engine, config: config, gate: RequestGate(limit: 1))

        func makeBody(_ content: String) throws -> Data {
            let request = ChatCompletionRequest(
                model: nil,
                messages: [.init(role: .user, content: content)],
                maxTokens: nil,
                temperature: nil,
                topP: nil,
                stream: false,
                stop: nil
            )
            return try JSONEncoder().encode(request)
        }

        let body1 = try makeBody("request-1")
        let body2 = try makeBody("request-2")
        let body3 = try makeBody("request-3")

        let task1 = Task { await service.handleChatCompletions(body: body1) }
        try await Task.sleep(nanoseconds: 5_000_000)
        let task2 = Task { await service.handleChatCompletions(body: body2) }
        try await Task.sleep(nanoseconds: 5_000_000)
        let task3 = Task { await service.handleChatCompletions(body: body3) }

        let response1 = await task1.value
        let response2 = await task2.value
        let response3 = await task3.value

        XCTAssertEqual(response1.statusCode, 200)
        XCTAssertEqual(response2.statusCode, 200)
        XCTAssertEqual(response3.statusCode, 200)

        let decoded1 = try JSONDecoder().decode(ChatCompletionResponse.self, from: response1.body)
        let decoded2 = try JSONDecoder().decode(ChatCompletionResponse.self, from: response2.body)
        let decoded3 = try JSONDecoder().decode(ChatCompletionResponse.self, from: response3.body)

        XCTAssertEqual(decoded1.choices.first?.message.content, "reply-1")
        XCTAssertEqual(decoded2.choices.first?.message.content, "reply-2")
        XCTAssertEqual(decoded3.choices.first?.message.content, "reply-3")

        let stats = await engine.stats()
        XCTAssertEqual(stats.sequence, 3)
        XCTAssertEqual(stats.maxActive, 1)
    }

    func testRejectsClientMaxTokensOverServerLimit() async throws {
        let config = ServerConfig(backend: .mock, maxOutputTokens: 64)
        let service = ChatService(engine: TestEngine(), config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: nil,
            messages: [.init(role: .user, content: "ping")],
            maxTokens: 128,
            temperature: nil,
            topP: nil,
            stream: false,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)

        XCTAssertEqual(response.statusCode, 400)
    }

    func testUsesCappedDefaultMaxTokensWhenClientDoesNotSpecify() async throws {
        let engine = CaptureMaxTokensEngine()
        let config = ServerConfig(backend: .mock, defaultMaxTokens: 256, maxOutputTokens: 64)
        let service = ChatService(engine: engine, config: config, gate: RequestGate(limit: 1))

        let request = ChatCompletionRequest(
            model: nil,
            messages: [.init(role: .user, content: "ping")],
            maxTokens: nil,
            temperature: nil,
            topP: nil,
            stream: false,
            stop: nil
        )

        let body = try JSONEncoder().encode(request)
        let response = await service.handleChatCompletions(body: body)
        XCTAssertEqual(response.statusCode, 200)

        let captured = await engine.captured()
        XCTAssertEqual(captured, [64])
    }
}
