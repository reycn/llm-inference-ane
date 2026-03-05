import XCTest
@testable import ANELLMServer

final class ChatPromptBuilderTests: XCTestCase {
    func testGemmaPromptIncludesRolesAndAssistantHeader() {
        let prompt = ChatPromptBuilder.buildGemmaPrompt(from: [
            .init(role: .system, content: "You are concise."),
            .init(role: .user, content: "Hello"),
            .init(role: .assistant, content: "Hi")
        ])

        XCTAssertTrue(prompt.contains("<start_of_turn>system"))
        XCTAssertTrue(prompt.contains("<start_of_turn>user"))
        XCTAssertTrue(prompt.contains("<start_of_turn>model"))
        XCTAssertTrue(prompt.hasSuffix("<start_of_turn>model"))
    }
}
