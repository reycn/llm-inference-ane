import Foundation

public struct ANEMLLSplitModelLayout: Sendable, Equatable {
    public var rootPath: String
    public var embeddingsPath: String
    public var ffnPaths: [String]
    public var lmHeadPath: String
    public var contextLength: Int
    public var vocabSize: Int?
    public var lmHeadChunkSizes: [Int]?

    public init(
        rootPath: String,
        embeddingsPath: String,
        ffnPaths: [String],
        lmHeadPath: String,
        contextLength: Int,
        vocabSize: Int?,
        lmHeadChunkSizes: [Int]?
    ) {
        self.rootPath = rootPath
        self.embeddingsPath = embeddingsPath
        self.ffnPaths = ffnPaths
        self.lmHeadPath = lmHeadPath
        self.contextLength = max(32, contextLength)
        self.vocabSize = vocabSize
        self.lmHeadChunkSizes = lmHeadChunkSizes
    }

    public static func detect(fromResolvedArtifactPath modelPath: String) -> ANEMLLSplitModelLayout? {
        let artifactURL = URL(fileURLWithPath: modelPath).standardizedFileURL
        let rootURL = artifactURL.deletingLastPathComponent()
        let fm = FileManager.default

        let metaURL = rootURL.appendingPathComponent("meta.yaml")
        guard fm.fileExists(atPath: metaURL.path) else {
            return nil
        }

        let metaText = (try? String(contentsOf: metaURL, encoding: .utf8)) ?? ""
        let params = parseMetaYAML(text: metaText)

        let embeddingsName = params["embeddings"] ?? findArtifactFile(in: rootURL, hints: ["embedding"])
        let ffnName = params["ffn"] ?? findArtifactFile(in: rootURL, hints: ["ffn", "chunk"])
        let lmHeadName = params["lm_head"] ?? findArtifactFile(in: rootURL, hints: ["lm_head", "lmhead"])

        guard
            let embeddingsName,
            let ffnName,
            let lmHeadName
        else {
            return nil
        }

        let embeddingsURL = rootURL.appendingPathComponent(embeddingsName)
        let ffnURL = rootURL.appendingPathComponent(ffnName)
        let lmHeadURL = rootURL.appendingPathComponent(lmHeadName)

        guard
            fm.fileExists(atPath: embeddingsURL.path),
            fm.fileExists(atPath: ffnURL.path),
            fm.fileExists(atPath: lmHeadURL.path)
        else {
            return nil
        }

        let contextLength = parseInt(params["context_length"]) ?? 4096
        let numChunks = max(1, parseInt(params["num_chunks"]) ?? 1)
        let vocabSize = parseInt(params["vocab_size"])
        let chunkSizes = parseIntList(params["lm_head_chunk_sizes"])
        let ffnPaths = resolveFFNPaths(
            rootURL: rootURL,
            firstFFNName: ffnName,
            declaredNumChunks: numChunks
        ).map(\.path)

        return ANEMLLSplitModelLayout(
            rootPath: rootURL.path,
            embeddingsPath: embeddingsURL.path,
            ffnPaths: ffnPaths,
            lmHeadPath: lmHeadURL.path,
            contextLength: contextLength,
            vocabSize: vocabSize,
            lmHeadChunkSizes: chunkSizes
        )
    }

    private static func parseMetaYAML(text: String) -> [String: String] {
        var result: [String: String] = [:]
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") {
                continue
            }
            guard let idx = line.firstIndex(of: ":") else {
                continue
            }
            let key = String(line[..<idx]).trimmingCharacters(in: .whitespaces)
            let value = String(line[line.index(after: idx)...]).trimmingCharacters(in: .whitespaces)
            if key.isEmpty || value.isEmpty {
                continue
            }

            switch key {
            case "embeddings", "ffn", "lm_head", "context_length", "num_chunks", "vocab_size", "lm_head_chunk_sizes":
                result[key] = value
            default:
                continue
            }
        }
        return result
    }

    private static func parseInt(_ raw: String?) -> Int? {
        guard let raw else { return nil }
        return Int(raw.trimmingCharacters(in: CharacterSet(charactersIn: "\"'")))
    }

    private static func parseIntList(_ raw: String?) -> [Int]? {
        guard var raw else { return nil }
        raw = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard raw.hasPrefix("["), raw.hasSuffix("]") else {
            return nil
        }

        let payload = String(raw.dropFirst().dropLast())
        let items = payload.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        if items.isEmpty {
            return nil
        }

        var values: [Int] = []
        values.reserveCapacity(items.count)
        for item in items {
            guard let value = Int(item), value > 0 else {
                return nil
            }
            values.append(value)
        }
        return values
    }

    private static func findArtifactFile(in rootURL: URL, hints: [String]) -> String? {
        guard let items = try? FileManager.default.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) else {
            return nil
        }

        let artifacts = items.filter { item in
            let ext = item.pathExtension.lowercased()
            return ext == "mlmodelc" || ext == "mlpackage" || ext == "mlmodel"
        }

        let ranked = artifacts.sorted { lhs, rhs in
            score(lhs.lastPathComponent, hints: hints) > score(rhs.lastPathComponent, hints: hints)
        }

        guard let best = ranked.first, score(best.lastPathComponent, hints: hints) > 0 else {
            return nil
        }
        return best.lastPathComponent
    }

    private static func score(_ filename: String, hints: [String]) -> Int {
        let lower = filename.lowercased()
        var total = 0
        for hint in hints where lower.contains(hint) {
            total += 1
        }
        return total
    }

    private static func resolveFFNPaths(rootURL: URL, firstFFNName: String, declaredNumChunks: Int) -> [URL] {
        let firstURL = rootURL.appendingPathComponent(firstFFNName)
        guard declaredNumChunks > 1 else {
            return [firstURL]
        }

        let lower = firstFFNName.lowercased()
        guard let chunkRange = lower.range(of: "_chunk_") else {
            return [firstURL]
        }
        let prefix = String(firstFFNName[..<chunkRange.lowerBound])

        let ext = firstURL.pathExtension
        var resolved: [URL] = []
        resolved.reserveCapacity(declaredNumChunks)
        for idx in 1...declaredNumChunks {
            let candidate = rootURL.appendingPathComponent("\(prefix)_chunk_\(String(format: "%02d", idx))of\(String(format: "%02d", declaredNumChunks)).\(ext)")
            if FileManager.default.fileExists(atPath: candidate.path) {
                resolved.append(candidate)
            }
        }

        return resolved.isEmpty ? [firstURL] : resolved
    }
}
