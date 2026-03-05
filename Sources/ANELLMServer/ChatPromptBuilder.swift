import Foundation

public enum ChatPromptBuilder {
    public static func buildGemmaPrompt(from messages: [ChatMessage]) -> String {
        var lines: [String] = []
        for message in messages {
            switch message.role {
            case .system:
                lines.append("<start_of_turn>system")
            case .user:
                lines.append("<start_of_turn>user")
            case .assistant:
                lines.append("<start_of_turn>model")
            }
            lines.append(message.content.trimmingCharacters(in: .whitespacesAndNewlines))
            lines.append("<end_of_turn>")
        }
        lines.append("<start_of_turn>model")
        return lines.joined(separator: "\n")
    }
}
