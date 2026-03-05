import XCTest
@testable import ANELLMServer

final class MockEngineTests: XCTestCase {
    func testMockReturnsJsonForJsonOnlyTitlePrompt() async throws {
        let engine = MockEchoEngine()
        let request = GenerationRequest(
            prompt: "Please output title. only the JSON object is allowed",
            maxTokens: 32,
            temperature: 0,
            topP: 1,
            stop: []
        )

        let result = try await engine.generate(request)
        let data = Data(result.text.utf8)
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]

        XCTAssertEqual(object?["title"] as? String, "Mock Title")
    }
}
