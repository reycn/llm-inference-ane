import Foundation

public protocol UnloadableInferenceEngine: InferenceEngine, AnyObject {
    func unloadModel()
}

public actor IdleUnloadMonitor {
    private let idleTimeoutMs: Int
    private let checkIntervalMs: Int
    private let onIdleUnload: @Sendable () -> Void

    private var lastRequestAt: ContinuousClock.Instant = .now
    private var hasSeenRequest = false
    private var didUnloadSinceLastRequest = false
    private var loopTask: Task<Void, Never>?

    public init(
        idleTimeoutMs: Int = 300_000,
        checkIntervalMs: Int = 30_000,
        onIdleUnload: @escaping @Sendable () -> Void
    ) {
        self.idleTimeoutMs = max(1, idleTimeoutMs)
        self.checkIntervalMs = max(1, min(checkIntervalMs, idleTimeoutMs))
        self.onIdleUnload = onIdleUnload
    }

    public func start() {
        guard loopTask == nil else { return }
        loopTask = Task { [weak self] in
            guard let self else { return }
            await self.monitorLoop()
        }
    }

    public func stop() {
        loopTask?.cancel()
        loopTask = nil
    }

    public func markRequest() {
        hasSeenRequest = true
        didUnloadSinceLastRequest = false
        lastRequestAt = .now
    }

    private func monitorLoop() async {
        let intervalNs = UInt64(checkIntervalMs) * 1_000_000

        while !Task.isCancelled {
            do {
                try await Task.sleep(nanoseconds: intervalNs)
            } catch {
                return
            }

            guard hasSeenRequest else {
                continue
            }
            if didUnloadSinceLastRequest {
                continue
            }

            let elapsed = lastRequestAt.duration(to: .now)
            let idleMs = Int(elapsed.components.seconds * 1_000 + elapsed.components.attoseconds / 1_000_000_000_000_000)
            if idleMs >= idleTimeoutMs {
                onIdleUnload()
                didUnloadSinceLastRequest = true
            }
        }
    }
}
