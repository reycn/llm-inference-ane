import Foundation

public func withTimeout<T: Sendable>(
    milliseconds: Int,
    operation: @Sendable @escaping () async throws -> T
) async throws -> T {
    let timeoutNs = UInt64(milliseconds) * 1_000_000

    return try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask {
            try await operation()
        }

        group.addTask {
            try await Task.sleep(nanoseconds: timeoutNs)
            throw ServerError.timeout("Request timed out after \(milliseconds)ms")
        }

        guard let first = try await group.next() else {
            throw ServerError.internalError("Timeout group returned no result")
        }

        group.cancelAll()
        return first
    }
}
