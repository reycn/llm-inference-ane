import XCTest
@testable import ANELLMServer

final class ProcessSupervisorTests: XCTestCase {
    func testParseInstancePIDsOnlyMatchesANEAndExcludesCurrentPID() {
        let psOutput = """
          101 launchd /sbin/launchd
          200 ane-llm ./.build/release/ane-llm --port 8080
          201 ane-llm /usr/local/bin/ane-llm --port 8081
          202 ane-llmPackageTests /tmp/ane-llmPackageTests
          203 swift swift test
        """

        let pids = ProcessSupervisor.parseInstancePIDs(psOutput: psOutput, currentPID: 200)
        XCTAssertEqual(pids, [201])
    }

    func testParseInstancePIDsSupportsPathLikeComm() {
        let psOutput = """
          400 /Users/me/.build/release/ane-llm /Users/me/.build/release/ane-llm --backend mock
          401 /usr/bin/zsh -lc echo test
        """

        let pids = ProcessSupervisor.parseInstancePIDs(psOutput: psOutput, currentPID: 999)
        XCTAssertEqual(pids, [400])
    }
}
