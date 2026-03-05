import Foundation

public enum ModelSource: Sendable, Equatable {
    case local(path: String)
    case huggingFace(repo: String, revision: String?)
}

public struct ModelResolution: Sendable, Equatable {
    public var modelPath: String
    public var modelName: String?

    public init(modelPath: String, modelName: String?) {
        self.modelPath = modelPath
        self.modelName = modelName
    }
}

public protocol HFModelDownloading {
    func download(repo: String, revision: String?, cacheDir: String) throws -> URL
}

public struct ModelResolver {
    public static func resolve(
        modelSpec: String,
        cacheDir: String,
        downloader: HFModelDownloading = GitHFModelDownloader()
    ) throws -> ModelResolution {
        let source = try parseModelSource(modelSpec)
        let modelURL: URL

        switch source {
        case .local(let path):
            modelURL = try normalizeAndValidateExistingPath(path)
        case .huggingFace(let repo, let revision):
            modelURL = try downloader.download(repo: repo, revision: revision, cacheDir: cacheDir)
        }

        let artifactURL = try locateCoreMLArtifact(in: modelURL)
        let modelName = try inferModelName(modelRoot: modelURL, modelArtifact: artifactURL, source: source)

        return ModelResolution(modelPath: artifactURL.path, modelName: modelName)
    }

    public static func parseModelSource(_ rawSpec: String) throws -> ModelSource {
        let spec = rawSpec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spec.isEmpty else {
            throw ServerError.invalidArgument("--model must not be empty")
        }

        if spec.hasPrefix("hf://") {
            let payload = String(spec.dropFirst(5))
            guard !payload.isEmpty else {
                throw ServerError.invalidArgument("Invalid HF model spec: \(spec)")
            }
            let parts = payload.split(separator: "@", maxSplits: 1, omittingEmptySubsequences: false)
            let repo = String(parts[0])
            guard repo.contains("/") else {
                throw ServerError.invalidArgument("HF repo must be owner/repo, got: \(repo)")
            }
            let revision = parts.count == 2 ? String(parts[1]) : nil
            return .huggingFace(repo: repo, revision: revision?.isEmpty == true ? nil : revision)
        }

        return .local(path: spec)
    }

    public static func normalizePath(_ rawPath: String) -> String {
        let expanded: String
        if rawPath.hasPrefix("~/") {
            expanded = NSString(string: rawPath).expandingTildeInPath
        } else {
            expanded = rawPath
        }
        return URL(fileURLWithPath: expanded).standardized.path
    }

    public static func normalizeAndValidateExistingPath(_ rawPath: String) throws -> URL {
        let path = normalizePath(rawPath)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory) else {
            throw ServerError.invalidArgument("Model path does not exist: \(path)")
        }
        return URL(fileURLWithPath: path)
    }

    public static func locateCoreMLArtifact(in baseURL: URL) throws -> URL {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: baseURL.path, isDirectory: &isDirectory) else {
            throw ServerError.invalidArgument("Model path does not exist: \(baseURL.path)")
        }

        let supportedExtensions = ["mlmodelc", "mlpackage", "mlmodel"]

        if !isDirectory.boolValue {
            guard supportedExtensions.contains(baseURL.pathExtension.lowercased()) else {
                throw ServerError.invalidArgument("Unsupported model file type: \(baseURL.path). Need .mlmodelc/.mlpackage/.mlmodel")
            }
            return baseURL
        }

        if supportedExtensions.contains(baseURL.pathExtension.lowercased()) {
            return baseURL
        }

        var candidates: [URL] = []
        if let enumerator = FileManager.default.enumerator(
            at: baseURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for case let item as URL in enumerator {
                if supportedExtensions.contains(item.pathExtension.lowercased()) {
                    candidates.append(item)
                }
            }
        }

        guard !candidates.isEmpty else {
            throw ServerError.invalidArgument(
                "No CoreML artifact found under \(baseURL.path). Expected .mlmodelc/.mlpackage/.mlmodel"
            )
        }

        return chooseBestCandidate(from: candidates)
    }

    private static func chooseBestCandidate(from candidates: [URL]) -> URL {
        let priority: [String: Int] = ["mlmodelc": 0, "mlpackage": 1, "mlmodel": 2]
        return candidates.sorted { lhs, rhs in
            let lp = priority[lhs.pathExtension.lowercased(), default: 99]
            let rp = priority[rhs.pathExtension.lowercased(), default: 99]
            if lp != rp { return lp < rp }
            if lhs.path.count != rhs.path.count { return lhs.path.count < rhs.path.count }
            return lhs.path < rhs.path
        }.first!
    }

    public static func inferModelName(modelRoot: URL, modelArtifact: URL, source: ModelSource) throws -> String? {
        let artifactParent: URL
        var isDirectory: ObjCBool = false

        if FileManager.default.fileExists(atPath: modelArtifact.path, isDirectory: &isDirectory), isDirectory.boolValue {
            artifactParent = modelArtifact.deletingLastPathComponent()
        } else {
            artifactParent = modelArtifact.deletingLastPathComponent()
        }

        let searchRoots = [modelRoot, artifactParent]
        for root in searchRoots {
            let configFiles = [
                root.appendingPathComponent("config.json"),
                root.appendingPathComponent("model_config.json"),
                root.appendingPathComponent("tokenizer_config.json"),
            ]
            for fileURL in configFiles where FileManager.default.fileExists(atPath: fileURL.path) {
                if let name = try readModelName(from: fileURL) {
                    return name
                }
            }
        }

        switch source {
        case .huggingFace(let repo, _):
            return repo
        case .local:
            return modelRoot.lastPathComponent
        }
    }

    private static func readModelName(from fileURL: URL) throws -> String? {
        let data = try Data(contentsOf: fileURL)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }

        let keys = ["model_name", "name", "_name_or_path", "model_id"]
        for key in keys {
            if let value = object[key] as? String {
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    return trimmed
                }
            }
        }
        return nil
    }
}

public struct GitHFModelDownloader: HFModelDownloading {
    public init() {}

    public func download(repo: String, revision: String?, cacheDir: String) throws -> URL {
        let cachePath = ModelResolver.normalizePath(cacheDir)
        let root = URL(fileURLWithPath: cachePath)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let revisionLabel = sanitizeForPath(revision ?? "main")
        let repoLabel = sanitizeForPath(repo.replacingOccurrences(of: "/", with: "--"))
        let destination = root.appendingPathComponent("\(repoLabel)@\(revisionLabel)")

        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: destination.path, isDirectory: &isDirectory), isDirectory.boolValue {
            return destination
        }

        let repoURL = "https://huggingface.co/\(repo)"
        var cloneArgs = ["git", "clone", "--depth", "1"]
        if let revision, !revision.isEmpty {
            cloneArgs.append(contentsOf: ["--branch", revision])
        }
        cloneArgs.append(contentsOf: [repoURL, destination.path])

        do {
            _ = try runCommand(args: cloneArgs)
        } catch {
            throw ServerError.internalError("Failed to download HF model \(repo): \(error.localizedDescription)")
        }

        if hasGitLFS() {
            _ = try? runCommand(args: ["git", "lfs", "pull"], currentDirectory: destination)
        }

        return destination
    }

    private func hasGitLFS() -> Bool {
        (try? runCommand(args: ["git", "lfs", "version"])) != nil
    }

    private func sanitizeForPath(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        return raw.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" }.map(String.init).joined()
    }

    private func runCommand(args: [String], currentDirectory: URL? = nil) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = args
        process.currentDirectoryURL = currentDirectory

        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr

        try process.run()
        process.waitUntilExit()

        let outData = stdout.fileHandleForReading.readDataToEndOfFile()
        let errData = stderr.fileHandleForReading.readDataToEndOfFile()

        let outText = String(data: outData, encoding: .utf8) ?? ""
        let errText = String(data: errData, encoding: .utf8) ?? ""

        guard process.terminationStatus == 0 else {
            let message = [outText, errText].joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            throw ServerError.internalError("Command failed: \(args.joined(separator: " "))\n\(message)")
        }

        return outText
    }
}
