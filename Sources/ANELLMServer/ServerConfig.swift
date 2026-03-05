import Foundation

public enum BackendKind: String, Sendable {
    case mock = "mock"
    case coreMLGemma = "coreml-gemma"
    case coreMLGemmaKV = "coreml-gemma-kv"
}

public struct CoreMLBackendConfig: Sendable {
    // User-provided model source: local path or hf://repo[@revision]
    public var model: String
    public var modelCacheDir: String

    // Resolved compiled model path (.mlmodelc directory)
    public var modelPath: String?

    public var inputFeature: String
    public var outputFeature: String
    public var maxTokensFeature: String?
    public var temperatureFeature: String?
    public var topPFeature: String?
    public var kvInputIDsFeature: String
    public var kvLogitsFeature: String
    public var kvPositionIDsFeature: String?
    public var kvUseCacheFeature: String?
    public var kvEOSID: Int
    public var kvBOSID: Int

    public init(
        model: String,
        modelCacheDir: String = "~/.ane-llm/models",
        modelPath: String? = nil,
        inputFeature: String = "prompt",
        outputFeature: String = "generated_text",
        maxTokensFeature: String? = "max_tokens",
        temperatureFeature: String? = "temperature",
        topPFeature: String? = "top_p",
        kvInputIDsFeature: String = "input_ids",
        kvLogitsFeature: String = "logits",
        kvPositionIDsFeature: String? = "position_ids",
        kvUseCacheFeature: String? = "use_cache",
        kvEOSID: Int = 1,
        kvBOSID: Int = 2
    ) {
        self.model = model
        self.modelCacheDir = modelCacheDir
        self.modelPath = modelPath
        self.inputFeature = inputFeature
        self.outputFeature = outputFeature
        self.maxTokensFeature = maxTokensFeature
        self.temperatureFeature = temperatureFeature
        self.topPFeature = topPFeature
        self.kvInputIDsFeature = kvInputIDsFeature
        self.kvLogitsFeature = kvLogitsFeature
        self.kvPositionIDsFeature = kvPositionIDsFeature
        self.kvUseCacheFeature = kvUseCacheFeature
        self.kvEOSID = kvEOSID
        self.kvBOSID = kvBOSID
    }
}

public struct ServerConfig: Sendable {
    public static let defaultCoreMLModel = "~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit"
    public static let conservativeIdleMsDefault = 300_000

    public var host: String
    public var port: UInt16
    public var backend: BackendKind
    public var modelName: String
    public var maxConcurrentRequests: Int
    public var requestTimeoutMs: Int
    public var maxInputCharacters: Int
    public var defaultMaxTokens: Int
    public var maxOutputTokens: Int
    public var conservativeMode: Bool
    public var conservativeIdleMs: Int
    public var coreML: CoreMLBackendConfig?

    public init(
        host: String = "127.0.0.1",
        port: UInt16 = 8080,
        backend: BackendKind = .mock,
        modelName: String = "gemma-local",
        maxConcurrentRequests: Int = 2,
        requestTimeoutMs: Int = 60_000,
        maxInputCharacters: Int = 20_000,
        defaultMaxTokens: Int = 384,
        maxOutputTokens: Int = 1024,
        conservativeMode: Bool = false,
        conservativeIdleMs: Int = Self.conservativeIdleMsDefault,
        coreML: CoreMLBackendConfig? = nil
    ) {
        self.host = host
        self.port = port
        self.backend = backend
        self.modelName = modelName
        self.maxConcurrentRequests = maxConcurrentRequests
        self.requestTimeoutMs = requestTimeoutMs
        self.maxInputCharacters = maxInputCharacters
        self.defaultMaxTokens = defaultMaxTokens
        self.maxOutputTokens = maxOutputTokens
        self.conservativeMode = conservativeMode
        self.conservativeIdleMs = conservativeIdleMs
        self.coreML = coreML
    }

    public static func parse(arguments: [String]) throws -> ServerConfig {
        var config = ServerConfig()
        var model: String?
        var modelCacheDir = "~/.ane-llm/models"

        var inputFeature = "prompt"
        var outputFeature = "generated_text"
        var maxTokensFeature: String? = "max_tokens"
        var temperatureFeature: String? = "temperature"
        var topPFeature: String? = "top_p"
        var kvInputIDsFeature = "input_ids"
        var kvLogitsFeature = "logits"
        var kvPositionIDsFeature: String? = "position_ids"
        var kvUseCacheFeature: String? = "use_cache"
        var kvEOSID = 1
        var kvBOSID = 2

        var index = 0
        while index < arguments.count {
            let arg = arguments[index]
            if arg == "--help" || arg == "-h" {
                throw ServerError.unsupported(usage())
            }

            func value(for name: String) throws -> String {
                let next = index + 1
                guard next < arguments.count else {
                    throw ServerError.invalidArgument("Expected value after \(name)")
                }
                return arguments[next]
            }

            switch arg {
            case "--host":
                config.host = try value(for: arg)
                index += 2
            case "--port":
                let raw = try value(for: arg)
                guard let port = UInt16(raw) else {
                    throw ServerError.invalidArgument("Invalid port: \(raw)")
                }
                config.port = port
                index += 2
            case "--backend":
                let raw = try value(for: arg)
                guard let backend = BackendKind(rawValue: raw) else {
                    throw ServerError.invalidArgument("Unsupported backend: \(raw)")
                }
                config.backend = backend
                index += 2
            case "--model-name":
                config.modelName = try value(for: arg)
                index += 2
            case "--model":
                model = try value(for: arg)
                index += 2
            case "--model-path":
                // Backward compatibility.
                model = try value(for: arg)
                index += 2
            case "--model-cache-dir":
                modelCacheDir = try value(for: arg)
                index += 2
            case "--input-feature":
                inputFeature = try value(for: arg)
                index += 2
            case "--output-feature":
                outputFeature = try value(for: arg)
                index += 2
            case "--max-tokens-feature":
                let raw = try value(for: arg)
                maxTokensFeature = raw == "none" ? nil : raw
                index += 2
            case "--temperature-feature":
                let raw = try value(for: arg)
                temperatureFeature = raw == "none" ? nil : raw
                index += 2
            case "--top-p-feature":
                let raw = try value(for: arg)
                topPFeature = raw == "none" ? nil : raw
                index += 2
            case "--kv-input-ids-feature":
                kvInputIDsFeature = try value(for: arg)
                index += 2
            case "--kv-logits-feature":
                kvLogitsFeature = try value(for: arg)
                index += 2
            case "--kv-position-ids-feature":
                let raw = try value(for: arg)
                kvPositionIDsFeature = raw == "none" ? nil : raw
                index += 2
            case "--kv-use-cache-feature":
                let raw = try value(for: arg)
                kvUseCacheFeature = raw == "none" ? nil : raw
                index += 2
            case "--kv-eos-id":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed >= 0 else {
                    throw ServerError.invalidArgument("Invalid kv-eos-id: \(raw)")
                }
                kvEOSID = parsed
                index += 2
            case "--kv-bos-id":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed >= 0 else {
                    throw ServerError.invalidArgument("Invalid kv-bos-id: \(raw)")
                }
                kvBOSID = parsed
                index += 2
            case "--max-concurrency":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ServerError.invalidArgument("Invalid max concurrency: \(raw)")
                }
                config.maxConcurrentRequests = parsed
                index += 2
            case "--timeout-ms":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ServerError.invalidArgument("Invalid timeout-ms: \(raw)")
                }
                config.requestTimeoutMs = parsed
                index += 2
            case "--max-input-chars":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ServerError.invalidArgument("Invalid max-input-chars: \(raw)")
                }
                config.maxInputCharacters = parsed
                index += 2
            case "--default-max-tokens":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ServerError.invalidArgument("Invalid default-max-tokens: \(raw)")
                }
                config.defaultMaxTokens = parsed
                index += 2
            case "--max-token", "--max-tokens":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ServerError.invalidArgument("Invalid max-token: \(raw)")
                }
                config.maxOutputTokens = parsed
                index += 2
            case "--conservative":
                config.conservativeMode = true
                index += 1
            case "--conservative-idle-ms":
                let raw = try value(for: arg)
                guard let parsed = Int(raw), parsed >= 1_000 else {
                    throw ServerError.invalidArgument("Invalid conservative-idle-ms: \(raw), must be >= 1000")
                }
                config.conservativeIdleMs = parsed
                index += 2
            default:
                throw ServerError.invalidArgument("Unknown argument: \(arg)")
            }
        }

        if config.maxOutputTokens > 4096 {
            throw ServerError.invalidArgument("max-token must be <= 4096")
        }
        if config.defaultMaxTokens > config.maxOutputTokens {
            config.defaultMaxTokens = config.maxOutputTokens
        }

        if config.backend == .coreMLGemma || config.backend == .coreMLGemmaKV {
            let selectedModel = model ?? Self.defaultCoreMLModel
            config.coreML = CoreMLBackendConfig(
                model: selectedModel,
                modelCacheDir: modelCacheDir,
                inputFeature: inputFeature,
                outputFeature: outputFeature,
                maxTokensFeature: maxTokensFeature,
                temperatureFeature: temperatureFeature,
                topPFeature: topPFeature,
                kvInputIDsFeature: kvInputIDsFeature,
                kvLogitsFeature: kvLogitsFeature,
                kvPositionIDsFeature: kvPositionIDsFeature,
                kvUseCacheFeature: kvUseCacheFeature,
                kvEOSID: kvEOSID,
                kvBOSID: kvBOSID
            )
        }

        return config
    }

    public static func usage() -> String {
        """
        Usage:
          ane-llm --backend mock [options]
          ane-llm --backend coreml-gemma [options]
          ane-llm --backend coreml-gemma-kv [options]
          ane-llm --backend coreml-gemma --model /path/to/model-or-folder [options]
          ane-llm --backend coreml-gemma --model hf://owner/repo[@revision] [options]

        Options:
          --host 127.0.0.1
          --port 8080
          --model-name gemma-local
          --max-concurrency 2
          --timeout-ms 60000
          --max-input-chars 20000
          --default-max-tokens 384
          --max-token 1024
          --conservative
          --conservative-idle-ms 300000

        Model options:
          (default) --model ~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit
          --model <local-path|hf://owner/repo[@revision]>
          --model-cache-dir ~/.ane-llm/models
          --model-path <...>   (deprecated, same as --model)

        CoreML feature options:
          --input-feature prompt
          --output-feature generated_text
          --max-tokens-feature max_tokens|none
          --temperature-feature temperature|none
          --top-p-feature top_p|none

        KV decode options (for coreml-gemma-kv):
          --kv-input-ids-feature input_ids
          --kv-logits-feature logits
          --kv-position-ids-feature position_ids|none
          --kv-use-cache-feature use_cache|none
          --kv-eos-id 1
          --kv-bos-id 2
        """
    }
}
