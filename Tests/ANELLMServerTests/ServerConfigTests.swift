import XCTest
@testable import ANELLMServer

final class ServerConfigTests: XCTestCase {
    func testReasonableDefaults() throws {
        let config = try ServerConfig.parse(arguments: [])
        XCTAssertEqual(config.host, "127.0.0.1")
        XCTAssertEqual(config.port, 8080)
        XCTAssertEqual(config.maxConcurrentRequests, 2)
        XCTAssertEqual(config.requestTimeoutMs, 60_000)
        XCTAssertEqual(config.maxInputCharacters, 20_000)
        XCTAssertEqual(config.defaultMaxTokens, 384)
        XCTAssertEqual(config.maxOutputTokens, 1024)
        XCTAssertEqual(config.conservativeMode, false)
        XCTAssertEqual(config.conservativeIdleMs, 300_000)
    }

    func testParseMockBackend() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "mock",
            "--port", "9090",
            "--max-concurrency", "2"
        ])

        XCTAssertEqual(config.backend, .mock)
        XCTAssertEqual(config.port, 9090)
        XCTAssertEqual(config.maxConcurrentRequests, 2)
    }

    func testCoreMLBackendUsesDefaultModelWhenMissing() throws {
        let config = try ServerConfig.parse(arguments: ["--backend", "coreml-gemma"])
        XCTAssertEqual(config.coreML?.model, ServerConfig.defaultCoreMLModel)
    }

    func testParseCoreMLBackendWithModel() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "coreml-gemma",
            "--model", "/tmp/gemma-model",
            "--model-cache-dir", "/tmp/hf-cache",
            "--input-feature", "prompt_text",
            "--output-feature", "text_out"
        ])

        XCTAssertEqual(config.backend, .coreMLGemma)
        XCTAssertEqual(config.coreML?.model, "/tmp/gemma-model")
        XCTAssertEqual(config.coreML?.modelCacheDir, "/tmp/hf-cache")
        XCTAssertEqual(config.coreML?.inputFeature, "prompt_text")
        XCTAssertEqual(config.coreML?.outputFeature, "text_out")
    }

    func testParseCoreMLKVBackendWithDefaults() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "coreml-gemma-kv",
            "--model", "/tmp/gemma-kv"
        ])

        XCTAssertEqual(config.backend, .coreMLGemmaKV)
        XCTAssertEqual(config.coreML?.kvInputIDsFeature, "input_ids")
        XCTAssertEqual(config.coreML?.kvLogitsFeature, "logits")
        XCTAssertEqual(config.coreML?.kvEOSID, 1)
        XCTAssertEqual(config.coreML?.kvBOSID, 2)
    }

    func testModelPathBackwardCompatibility() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "coreml-gemma",
            "--model-path", "/tmp/gemma.mlmodelc"
        ])

        XCTAssertEqual(config.coreML?.model, "/tmp/gemma.mlmodelc")
    }

    func testParseConservativeModeFlags() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "coreml-gemma",
            "--conservative",
            "--conservative-idle-ms", "90000"
        ])

        XCTAssertTrue(config.conservativeMode)
        XCTAssertEqual(config.conservativeIdleMs, 90_000)
    }

    func testParseMaxTokenLimit() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "mock",
            "--max-token", "512"
        ])

        XCTAssertEqual(config.maxOutputTokens, 512)
    }

    func testDefaultMaxTokensClampedByMaxToken() throws {
        let config = try ServerConfig.parse(arguments: [
            "--backend", "mock",
            "--default-max-tokens", "1024",
            "--max-token", "256"
        ])

        XCTAssertEqual(config.maxOutputTokens, 256)
        XCTAssertEqual(config.defaultMaxTokens, 256)
    }
}
