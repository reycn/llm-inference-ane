import XCTest
@testable import ANELLMServer

private actor UnloadCounter {
    private var value = 0

    func increment() {
        value += 1
    }

    func read() -> Int {
        value
    }
}

final class IdleUnloadMonitorTests: XCTestCase {
    func testDoesNotUnloadBeforeFirstRequest() async throws {
        let counter = UnloadCounter()
        let monitor = IdleUnloadMonitor(idleTimeoutMs: 60, checkIntervalMs: 10) {
            Task { await counter.increment() }
        }

        await monitor.start()
        try await Task.sleep(nanoseconds: 120_000_000)
        let first = await counter.read()
        XCTAssertEqual(first, 0)

        await monitor.stop()
    }

    func testUnloadsOnceAfterIdleAndAgainAfterNextRequest() async throws {
        let counter = UnloadCounter()
        let monitor = IdleUnloadMonitor(idleTimeoutMs: 60, checkIntervalMs: 10) {
            Task { await counter.increment() }
        }

        await monitor.start()

        await monitor.markRequest()
        try await Task.sleep(nanoseconds: 150_000_000)
        let afterFirstIdle = await counter.read()
        XCTAssertEqual(afterFirstIdle, 1)

        await monitor.markRequest()
        try await Task.sleep(nanoseconds: 150_000_000)
        let afterSecondIdle = await counter.read()
        XCTAssertEqual(afterSecondIdle, 2)

        await monitor.stop()
    }
}
