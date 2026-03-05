import Foundation
import XCTest
@testable import ANELLMServer

final class HTTPRequestParserTests: XCTestCase {
    func testParseValidPostRequest() throws {
        let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 13\r\n\r\n{\"ok\":true}  "
        let data = Data(raw.utf8)

        let request = try HTTPRequestParser.parse(data)
        XCTAssertEqual(request.method, "POST")
        XCTAssertEqual(request.path, "/v1/chat/completions")
        XCTAssertEqual(request.version, "HTTP/1.1")
        XCTAssertEqual(request.headers["host"], "localhost")
        XCTAssertEqual(String(data: request.body, encoding: .utf8), "{\"ok\":true}  ")
    }

    func testIncompleteBodyThrowsIncomplete() {
        let raw = "POST /x HTTP/1.1\r\nContent-Length: 100\r\n\r\nhello"
        let data = Data(raw.utf8)

        XCTAssertThrowsError(try HTTPRequestParser.parse(data)) { error in
            guard case HTTPRequestParseError.incomplete = error else {
                XCTFail("Expected incomplete error")
                return
            }
        }
    }
}
