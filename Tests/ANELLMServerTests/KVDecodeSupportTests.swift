import XCTest
@testable import ANELLMServer

final class KVDecodeSupportTests: XCTestCase {
    func testKVCacheSessionFirstPassAndIncrementalInput() {
        var session = KVCacheSession(promptTokenIDs: [11, 22, 33], bosTokenID: 2)

        let first = session.nextInputTokenIDs()
        XCTAssertEqual(first, [11, 22, 33])
        XCTAssertTrue(session.hasCache)

        session.appendGeneratedToken(44)
        let second = session.nextInputTokenIDs()
        XCTAssertEqual(second, [44])

        let position = session.positionIDs(forInputCount: 1)
        XCTAssertEqual(position, [3])
    }

    func testTopPSamplerGreedyWhenTemperatureZero() {
        let sampler = TopPSampler()
        let token = sampler.sample(logits: [0.1, 4.0, 0.2], temperature: 0.0, topP: 1.0)
        XCTAssertEqual(token, 1)
    }

    func testByteFallbackTokenizerRoundTrip() {
        let tokenizer = ByteFallbackTokenizer(eosTokenID: 1, bosTokenID: 2)
        let text = "hello"
        let encoded = tokenizer.encode(text)
        let decoded = tokenizer.decode(encoded)
        XCTAssertEqual(decoded, text)
    }
}
