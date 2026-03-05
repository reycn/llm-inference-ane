import Foundation

public enum ServerError: Error, LocalizedError, Sendable {
    case invalidArgument(String)
    case missingRequiredArgument(String)
    case invalidRequest(String)
    case unsupported(String)
    case portInUse(UInt16)
    case timeout(String)
    case internalError(String)

    public var errorDescription: String? {
        switch self {
        case .invalidArgument(let message):
            return message
        case .missingRequiredArgument(let name):
            return "Missing required argument: \(name)"
        case .invalidRequest(let message):
            return message
        case .unsupported(let message):
            return message
        case .portInUse(let port):
            return "Port \(port) is already in use"
        case .timeout(let message):
            return message
        case .internalError(let message):
            return message
        }
    }
}
