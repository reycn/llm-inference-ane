import Foundation
import XCTest
@testable import ANELLMServer

final class ANEMLLSplitModelLayoutTests: XCTestCase {
    func testDetectsLayoutFromMetaYAML() throws {
        let root = try makeTempDirectory()
        let modelRoot = root.appendingPathComponent("anemll-gemma")
        try FileManager.default.createDirectory(at: modelRoot, withIntermediateDirectories: true)

        let embeddings = modelRoot.appendingPathComponent("gemma3_embeddings_lut8.mlmodelc")
        let ffn = modelRoot.appendingPathComponent("gemma3_FFN_PF_lut6_chunk_01of01.mlmodelc")
        let lmHead = modelRoot.appendingPathComponent("gemma3_lm_head_lut6.mlmodelc")
        try FileManager.default.createDirectory(at: embeddings, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: ffn, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: lmHead, withIntermediateDirectories: true)

        let meta = """
        model_info:
          parameters:
            context_length: 4096
            vocab_size: 262144
            embeddings: gemma3_embeddings_lut8.mlmodelc
            ffn: gemma3_FFN_PF_lut6_chunk_01of01.mlmodelc
            lm_head: gemma3_lm_head_lut6.mlmodelc
            lm_head_chunk_sizes: [16384, 16384]
        """
        try Data(meta.utf8).write(to: modelRoot.appendingPathComponent("meta.yaml"))

        let detected = ANEMLLSplitModelLayout.detect(fromResolvedArtifactPath: lmHead.path)
        XCTAssertNotNil(detected)
        XCTAssertEqual(detected?.rootPath, modelRoot.path)
        XCTAssertEqual(detected?.embeddingsPath, embeddings.path)
        XCTAssertEqual(detected?.ffnPaths, [ffn.path])
        XCTAssertEqual(detected?.lmHeadPath, lmHead.path)
        XCTAssertEqual(detected?.contextLength, 4096)
        XCTAssertEqual(detected?.vocabSize, 262_144)
        XCTAssertEqual(detected?.lmHeadChunkSizes, [16_384, 16_384])
    }

    func testDetectsMultipleFFNChunksFromMeta() throws {
        let root = try makeTempDirectory()
        let modelRoot = root.appendingPathComponent("anemll-gemma-4b")
        try FileManager.default.createDirectory(at: modelRoot, withIntermediateDirectories: true)

        let embeddings = modelRoot.appendingPathComponent("gemma3_embeddings_lut4.mlmodelc")
        let ffn1 = modelRoot.appendingPathComponent("gemma3_FFN_PF_lut4_chunk_01of02.mlmodelc")
        let ffn2 = modelRoot.appendingPathComponent("gemma3_FFN_PF_lut4_chunk_02of02.mlmodelc")
        let lmHead = modelRoot.appendingPathComponent("gemma3_lm_head_lut4.mlmodelc")
        try FileManager.default.createDirectory(at: embeddings, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: ffn1, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: ffn2, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: lmHead, withIntermediateDirectories: true)

        let meta = """
        model_info:
          parameters:
            context_length: 4096
            num_chunks: 2
            embeddings: gemma3_embeddings_lut4.mlmodelc
            ffn: gemma3_FFN_PF_lut4_chunk_01of02.mlmodelc
            lm_head: gemma3_lm_head_lut4.mlmodelc
        """
        try Data(meta.utf8).write(to: modelRoot.appendingPathComponent("meta.yaml"))

        let detected = ANEMLLSplitModelLayout.detect(fromResolvedArtifactPath: lmHead.path)
        XCTAssertNotNil(detected)
        XCTAssertEqual(detected?.ffnPaths, [ffn1.path, ffn2.path])
    }

    func testReturnsNilWhenMetaMissing() throws {
        let root = try makeTempDirectory()
        let artifact = root.appendingPathComponent("model.mlmodelc")
        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)

        let detected = ANEMLLSplitModelLayout.detect(fromResolvedArtifactPath: artifact.path)
        XCTAssertNil(detected)
    }

    private func makeTempDirectory() throws -> URL {
        let base = URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = base.appendingPathComponent("ane-llm-layout-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}
