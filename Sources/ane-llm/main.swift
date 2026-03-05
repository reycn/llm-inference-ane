import ANELLMServer
import Dispatch
import Foundation

@main
struct ANELLMMain {
    private static let signalQueue = DispatchQueue(label: "ane-llm.signal")

    static func main() async {
        do {
            let terminated = try ProcessSupervisor.terminateOtherInstances()
            if terminated > 0 {
                print("[startup] terminated \(terminated) existing ane-llm instance(s).")
            }

            var config = try ServerConfig.parse(arguments: Array(CommandLine.arguments.dropFirst()))
            try resolveModelConfig(config: &config)
            let engine = try makeEngine(config: config)
            let gate = RequestGate(limit: config.maxConcurrentRequests)
            let monitor = await makeConservativeMonitorIfNeeded(config: config, engine: engine)

            let onInferenceRequest: ChatService.RequestHook?
            if let monitor {
                onInferenceRequest = {
                    await monitor.markRequest()
                }
            } else {
                onInferenceRequest = nil
            }

            let service = ChatService(
                engine: engine,
                config: config,
                gate: gate,
                onInferenceRequest: onInferenceRequest
            )

            let handler: HTTPHandler = { request in
                if request.method == "GET" && request.path == "/health" {
                    return await service.handleHealth()
                }

                if request.method == "GET" && request.path == "/v1/models" {
                    return await service.handleModels()
                }

                if request.method == "GET", request.path.hasPrefix("/v1/models/") {
                    let prefix = "/v1/models/"
                    let id = String(request.path.dropFirst(prefix.count))
                    return await service.handleModelByID(id)
                }

                if request.method == "POST" && request.path == "/v1/chat/completions" {
                    return await service.handleChatCompletions(body: request.body)
                }

                if request.path == "/v1/chat/completions" {
                    return HTTPResponse.text("Method Not Allowed", statusCode: 405)
                }

                return HTTPResponse.text("Not Found", statusCode: 404)
            }

            let server = try startServerWithPortRetry(
                host: config.host,
                preferredPort: config.port,
                maxAttempts: 3,
                handler: handler
            )
            let signalSources = installSignalHandler(server: server)
            _ = signalSources
            // Keep process alive in async main without dispatchMain trap.
            while true { try await Task.sleep(nanoseconds: 60 * 60 * 1_000_000_000) }
        } catch let error as ServerError {
            fputs("\(error.localizedDescription)\n\(ServerConfig.usage())\n", stderr)
            exit(2)
        } catch {
            fputs("Fatal: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func makeEngine(config: ServerConfig) throws -> InferenceEngine {
        switch config.backend {
        case .mock:
            return MockEchoEngine()
        case .coreMLGemma:
            guard let coreML = config.coreML else {
                throw ServerError.missingRequiredArgument("--model")
            }
            guard coreML.modelPath != nil else {
                throw ServerError.invalidArgument("Model path is unresolved, please check --model")
            }
            return CoreMLGemmaEngine(config: coreML)
        case .coreMLGemmaKV:
            guard let coreML = config.coreML else {
                throw ServerError.missingRequiredArgument("--model")
            }
            guard let modelPath = coreML.modelPath else {
                throw ServerError.invalidArgument("Model path is unresolved, please check --model")
            }

            if let layout = ANEMLLSplitModelLayout.detect(fromResolvedArtifactPath: modelPath) {
                guard #available(macOS 15.0, *) else {
                    throw ServerError.unsupported("ANEMLL split models require macOS 15.0+")
                }
                print("[model] detected ANEMLL split pipeline")
                print("[model] embeddings: \(layout.embeddingsPath)")
                print("[model] ffn chunks: \(layout.ffnPaths.count)")
                for path in layout.ffnPaths {
                    print("[model] ffn: \(path)")
                }
                print("[model] lm_head: \(layout.lmHeadPath)")
                return CoreMLANEMLLSplitEngine(config: coreML, layout: layout)
            }

            return CoreMLGemmaKVEngine(config: coreML)
        }
    }

    private static func resolveModelConfig(config: inout ServerConfig) throws {
        guard config.backend == .coreMLGemma || config.backend == .coreMLGemmaKV else { return }
        guard var coreML = config.coreML else {
            throw ServerError.missingRequiredArgument("--model")
        }

        let resolved = try ModelResolver.resolve(modelSpec: coreML.model, cacheDir: coreML.modelCacheDir)
        coreML.modelPath = resolved.modelPath
        config.coreML = coreML

        if let inferredModelName = resolved.modelName, !inferredModelName.isEmpty {
            config.modelName = inferredModelName
        }

        print("[model] source: \(coreML.model)")
        print("[model] resolved artifact: \(resolved.modelPath)")
        if let modelName = resolved.modelName {
            print("[model] response model name: \(modelName)")
        }
    }

    private static func installSignalHandler(server: HTTPServer) -> (DispatchSourceSignal, DispatchSourceSignal) {
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: signalQueue)
        sigInt.setEventHandler {
            server.stop()
            exit(0)
        }
        sigInt.resume()

        let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: signalQueue)
        sigTerm.setEventHandler {
            server.stop()
            exit(0)
        }
        sigTerm.resume()

        return (sigInt, sigTerm)
    }

    private static func makeConservativeMonitorIfNeeded(
        config: ServerConfig,
        engine: InferenceEngine
    ) async -> IdleUnloadMonitor? {
        guard config.conservativeMode else { return nil }
        guard let unloadable = engine as? UnloadableInferenceEngine else {
            fputs("[conservative] enabled but backend does not support unload, ignored.\n", stderr)
            return nil
        }

        let monitor = IdleUnloadMonitor(
            idleTimeoutMs: config.conservativeIdleMs,
            checkIntervalMs: min(30_000, config.conservativeIdleMs),
            onIdleUnload: {
                unloadable.unloadModel()
                print("[conservative] model unloaded after \(config.conservativeIdleMs)ms idle.")
            }
        )
        await monitor.start()
        print("[conservative] enabled, idle unload timeout: \(config.conservativeIdleMs)ms")
        return monitor
    }

    private static func startServerWithPortRetry(
        host: String,
        preferredPort: UInt16,
        maxAttempts: Int,
        handler: @escaping HTTPHandler
    ) throws -> HTTPServer {
        let totalAttempts = max(1, maxAttempts)
        var portInt = Int(preferredPort)
        var lastError: Error?

        for attempt in 0..<totalAttempts {
            guard portInt <= Int(UInt16.max) else {
                throw ServerError.invalidArgument("No available port after \(attempt) retries from \(preferredPort)")
            }

            let port = UInt16(portInt)
            let server = HTTPServer(host: host, port: port, handler: handler)
            do {
                try server.start()
                if attempt > 0 {
                    print("[startup] switched to available port \(port)")
                }
                return server
            } catch ServerError.portInUse {
                lastError = ServerError.portInUse(port)
                if attempt < totalAttempts - 1 {
                    fputs("[startup] port \(port) is occupied, retrying with \(port + 1)...\n", stderr)
                    portInt += 1
                    continue
                }
            } catch {
                throw error
            }
        }

        if let lastError {
            throw lastError
        }
        throw ServerError.internalError("Failed to start server on any candidate port")
    }
}
