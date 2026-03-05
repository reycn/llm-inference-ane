import Foundation
import XCTest
@testable import ANELLMServer

private struct FakeHFDownloader: HFModelDownloading {
    let repositoryPath: String

    func download(repo: String, revision: String?, cacheDir: String) throws -> URL {
        _ = repo
        _ = revision
        _ = cacheDir
        return URL(fileURLWithPath: repositoryPath)
    }
}

final class ModelResolverTests: XCTestCase {
    func testParseHuggingFaceModelSource() throws {
        let source = try ModelResolver.parseModelSource("hf://mlx-community/gemma-3n-E4B-it-lm-4bit@main")
        XCTAssertEqual(source, .huggingFace(repo: "mlx-community/gemma-3n-E4B-it-lm-4bit", revision: "main"))
    }

    func testResolveLocalDirectoryFindsArtifactAndNameFromConfig() throws {
        let root = try makeTempDirectory()
        let modelDir = root.appendingPathComponent("my-model")
        let artifact = modelDir.appendingPathComponent("gemma.mlmodelc")

        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)
        try Data("{\"model_name\":\"gemma-3n-e4b-it\"}".utf8)
            .write(to: modelDir.appendingPathComponent("config.json"))

        let resolution = try ModelResolver.resolve(modelSpec: modelDir.path, cacheDir: "/tmp/unused")
        XCTAssertEqual(
            URL(fileURLWithPath: resolution.modelPath).resolvingSymlinksInPath().path,
            artifact.resolvingSymlinksInPath().path
        )
        XCTAssertEqual(resolution.modelName, "gemma-3n-e4b-it")
    }

    func testResolveHFUsesDownloaderAndFallsBackToRepoName() throws {
        let root = try makeTempDirectory()
        let repoDir = root.appendingPathComponent("repo")
        let artifact = repoDir.appendingPathComponent("model.mlmodelc")

        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)

        let resolution = try ModelResolver.resolve(
            modelSpec: "hf://owner/repo@dev",
            cacheDir: "/tmp/unused",
            downloader: FakeHFDownloader(repositoryPath: repoDir.path)
        )

        XCTAssertEqual(
            URL(fileURLWithPath: resolution.modelPath).resolvingSymlinksInPath().path,
            artifact.resolvingSymlinksInPath().path
        )
        XCTAssertEqual(resolution.modelName, "owner/repo")
    }

    private func makeTempDirectory() throws -> URL {
        let base = URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = base.appendingPathComponent("ane-llm-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}
