@preconcurrency import Network
import Foundation

public typealias HTTPHandler = @Sendable (HTTPRequest) async -> HTTPResponse

public final class HTTPServer: @unchecked Sendable {
    private let host: String
    private let port: UInt16
    private let handler: HTTPHandler
    private let queue = DispatchQueue(label: "ane-llm.http", qos: .userInitiated)

    private var listener: NWListener?

    public init(host: String, port: UInt16, handler: @escaping HTTPHandler) {
        self.host = host
        self.port = port
        self.handler = handler
    }

    public func start() throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw ServerError.invalidArgument("Invalid listening port: \(port)")
        }

        let listener = try NWListener(using: .tcp, on: nwPort)
        self.listener = listener

        let startupState = ListenerStartupState()

        listener.stateUpdateHandler = { state in
            switch state {
            case .ready:
                startupState.markReady()
            case .failed(let error):
                startupState.markError(self.mapListenerError(error))
            default:
                break
            }
        }

        listener.newConnectionHandler = { [weak self] connection in
            self?.handleConnection(connection)
        }

        listener.start(queue: queue)
        try startupState.waitForStartup()
        print("[http] listening on \(host):\(port)")
    }

    public func stop() {
        listener?.cancel()
        listener = nil
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receive(on: connection, buffer: Data())
    }

    private func receive(on connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, isComplete, error in
            guard let self else { return }

            var mutableBuffer = buffer
            if let data, !data.isEmpty {
                mutableBuffer.append(data)
            }

            do {
                let request = try HTTPRequestParser.parse(mutableBuffer)
                Task {
                    let response = await self.handler(request)
                    await self.send(response: response, on: connection)
                }
                return
            } catch HTTPRequestParseError.incomplete {
                if isComplete {
                    connection.cancel()
                    return
                }
                if let error {
                    fputs("[http] receive error: \(error)\n", stderr)
                    connection.cancel()
                    return
                }
                self.receive(on: connection, buffer: mutableBuffer)
            } catch {
                let response = HTTPResponse.text("Bad Request", statusCode: 400)
                Task { await self.send(response: response, on: connection) }
            }
        }
    }

    private func send(response: HTTPResponse, on connection: NWConnection) async {
        if let stream = response.streamBody {
            await sendStreaming(response: response, stream: stream, on: connection)
            return
        }

        await sendAsync(connection: connection, content: response.serializedDataResponse())
        connection.cancel()
    }

    private func sendStreaming(response: HTTPResponse, stream: AsyncStream<Data>, on connection: NWConnection) async {
        var headers = response.headers
        headers["Transfer-Encoding"] = "chunked"
        headers["Connection"] = "close"
        headers.removeValue(forKey: "Content-Length")

        var lines: [String] = []
        lines.append("HTTP/1.1 \(response.statusCode) \(reasonPhrase(for: response.statusCode))")
        for (key, value) in headers {
            lines.append("\(key): \(value)")
        }
        lines.append("")
        lines.append("")

        let headerData = Data(lines.joined(separator: "\r\n").utf8)
        await sendAsync(connection: connection, content: headerData)

        for await payload in stream {
            guard !payload.isEmpty else { continue }
            await sendAsync(connection: connection, content: serializeChunk(payload))
        }

        await sendAsync(connection: connection, content: Data("0\r\n\r\n".utf8))
        connection.cancel()
    }

    private func serializeChunk(_ payload: Data) -> Data {
        var data = Data("\(String(payload.count, radix: 16))\r\n".utf8)
        data.append(payload)
        data.append(Data("\r\n".utf8))
        return data
    }

    private func sendAsync(connection: NWConnection, content: Data?) async {
        await withCheckedContinuation { continuation in
            connection.send(content: content, completion: .contentProcessed { _ in
                continuation.resume()
            })
        }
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

    private func mapListenerError(_ error: NWError) -> ServerError {
        if case .posix(let posix) = error, posix == .EADDRINUSE {
            return .portInUse(port)
        }
        return .internalError("HTTP listener failed: \(error)")
    }
}

private final class ListenerStartupState: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var error: ServerError?
    private var ready = false
    private var signaled = false

    func markReady() {
        lock.lock()
        defer { lock.unlock() }
        ready = true
        signalOnce()
    }

    func markError(_ error: ServerError) {
        lock.lock()
        defer { lock.unlock() }
        self.error = error
        signalOnce()
    }

    func waitForStartup(timeout: DispatchTimeInterval = .seconds(3)) throws {
        if semaphore.wait(timeout: .now() + timeout) == .timedOut {
            throw ServerError.internalError("Timed out while starting HTTP listener")
        }

        lock.lock()
        defer { lock.unlock() }
        if let error {
            throw error
        }
        if !ready {
            throw ServerError.internalError("HTTP listener failed before becoming ready")
        }
    }

    private func signalOnce() {
        guard !signaled else { return }
        signaled = true
        semaphore.signal()
    }
}
