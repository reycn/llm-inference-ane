import Foundation

public struct HTTPRequest: Sendable {
    public var method: String
    public var path: String
    public var version: String
    public var headers: [String: String]
    public var body: Data
}

public struct HTTPResponse: Sendable {
    public var statusCode: Int
    public var headers: [String: String]
    public var body: Data
    public var streamBody: AsyncStream<Data>?

    public init(
        statusCode: Int,
        headers: [String: String] = [:],
        body: Data = Data(),
        streamBody: AsyncStream<Data>? = nil
    ) {
        self.statusCode = statusCode
        self.headers = headers
        self.body = body
        self.streamBody = streamBody
    }

    public static func json<T: Encodable>(_ payload: T, statusCode: Int = 200) -> HTTPResponse {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]

        let body = (try? encoder.encode(payload)) ?? Data("{}".utf8)
        return HTTPResponse(
            statusCode: statusCode,
            headers: [
                "Content-Type": "application/json",
                "Content-Length": String(body.count),
                "Connection": "close",
            ],
            body: body
        )
    }

    public static func text(_ text: String, statusCode: Int) -> HTTPResponse {
        let body = Data(text.utf8)
        return HTTPResponse(
            statusCode: statusCode,
            headers: [
                "Content-Type": "text/plain; charset=utf-8",
                "Content-Length": String(body.count),
                "Connection": "close",
            ],
            body: body
        )
    }

    public static func sse(stream: AsyncStream<Data>, statusCode: Int = 200) -> HTTPResponse {
        HTTPResponse(
            statusCode: statusCode,
            headers: [
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "close",
            ],
            body: Data(),
            streamBody: stream
        )
    }

    public func serializedDataResponse() -> Data {
        var lines: [String] = []
        lines.append("HTTP/1.1 \(statusCode) \(reasonPhrase(for: statusCode))")
        for (key, value) in headers {
            lines.append("\(key): \(value)")
        }
        lines.append("")
        lines.append("")

        var data = Data(lines.joined(separator: "\r\n").utf8)
        data.append(body)
        return data
    }

    private func reasonPhrase(for code: Int) -> String {
        switch code {
        case 200: return "OK"
        case 400: return "Bad Request"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 408: return "Request Timeout"
        case 500: return "Internal Server Error"
        case 503: return "Service Unavailable"
        default: return "Unknown"
        }
    }
}

public enum HTTPRequestParseError: Error {
    case incomplete
    case invalid(String)
}

public enum HTTPRequestParser {
    private static let separator = Data("\r\n\r\n".utf8)

    public static func parse(_ data: Data) throws -> HTTPRequest {
        guard let headerRange = data.range(of: separator) else {
            throw HTTPRequestParseError.incomplete
        }

        let headerData = data.subdata(in: data.startIndex..<headerRange.lowerBound)
        guard let headerText = String(data: headerData, encoding: .utf8) else {
            throw HTTPRequestParseError.invalid("Headers are not valid UTF-8")
        }

        var lines = headerText.components(separatedBy: "\r\n")
        guard !lines.isEmpty else {
            throw HTTPRequestParseError.invalid("Missing request line")
        }

        let requestLine = lines.removeFirst()
        let requestComponents = requestLine.split(separator: " ", omittingEmptySubsequences: true)
        guard requestComponents.count == 3 else {
            throw HTTPRequestParseError.invalid("Invalid request line")
        }

        var headers: [String: String] = [:]
        for line in lines where !line.isEmpty {
            let parts = line.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else {
                throw HTTPRequestParseError.invalid("Invalid header line")
            }
            headers[String(parts[0]).lowercased()] = String(parts[1]).trimmingCharacters(in: .whitespaces)
        }

        let bodyStart = headerRange.upperBound
        let contentLength = Int(headers["content-length"] ?? "0") ?? 0
        let requiredLength = bodyStart + contentLength
        guard data.count >= requiredLength else {
            throw HTTPRequestParseError.incomplete
        }

        let body = data.subdata(in: bodyStart..<requiredLength)

        return HTTPRequest(
            method: String(requestComponents[0]),
            path: String(requestComponents[1]),
            version: String(requestComponents[2]),
            headers: headers,
            body: body
        )
    }
}
