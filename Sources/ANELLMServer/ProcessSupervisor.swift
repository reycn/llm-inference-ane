import Foundation
import Darwin

public enum ProcessSupervisor {
    // Startup policy: kill old ane-llm instances to ensure a single active instance.
    @discardableResult
    public static func terminateOtherInstances(currentPID: Int32 = getpid()) throws -> Int {
        let candidatePIDs = try discoverInstancePIDs(currentPID: currentPID)

        guard !candidatePIDs.isEmpty else {
            return 0
        }

        for pid in candidatePIDs {
            if kill(pid, SIGTERM) != 0 && errno != ESRCH {
                throw ServerError.internalError("Failed to terminate existing instance pid=\(pid), errno=\(errno)")
            }
        }

        let deadline = Date().addingTimeInterval(1.0)
        while Date() < deadline {
            let remaining = candidatePIDs.filter(isAlive(_:))
            if remaining.isEmpty {
                return candidatePIDs.count
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        for pid in candidatePIDs where isAlive(pid) {
            if kill(pid, SIGKILL) != 0 && errno != ESRCH {
                throw ServerError.internalError("Failed to force kill existing instance pid=\(pid), errno=\(errno)")
            }
        }

        return candidatePIDs.count
    }

    private static func discoverInstancePIDs(currentPID: Int32) throws -> [Int32] {
        do {
            let output = try runPGrep()
            return parsePIDLines(output, currentPID: currentPID)
        } catch {
            // Some constrained environments block pgrep/sysmond.
            // Fallback to parsing ps output instead of hard failing startup.
            do {
                let psOutput = try runPS()
                return parseInstancePIDs(psOutput: psOutput, currentPID: currentPID)
            } catch {
                fputs("[startup] warning: failed to inspect existing processes, skip single-instance cleanup.\n", stderr)
                return []
            }
        }
    }

    static func parsePIDLines(_ output: String, currentPID: Int32) -> [Int32] {
        output
            .split(whereSeparator: \.isNewline)
            .compactMap { Int32($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
            .filter { $0 != currentPID }
    }

    static func parseInstancePIDs(psOutput: String, currentPID: Int32) -> [Int32] {
        var pids: [Int32] = []
        let lines = psOutput.split(whereSeparator: \.isNewline)

        for line in lines {
            let parts = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: true)
            guard parts.count >= 2 else { continue }
            guard let pid = Int32(parts[0]) else { continue }
            if pid == currentPID { continue }

            let comm = String(parts[1])
            if isANEProcessCommand(comm) {
                pids.append(pid)
            }
        }

        return pids
    }

    private static func isANEProcessCommand(_ comm: String) -> Bool {
        let basename = URL(fileURLWithPath: comm).lastPathComponent
        return basename == "ane-llm"
    }

    private static func isAlive(_ pid: Int32) -> Bool {
        if kill(pid, 0) == 0 { return true }
        return errno == EPERM
    }

    private static func runPGrep() throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        process.arguments = ["-x", "ane-llm"]

        let output = Pipe()
        process.standardOutput = output
        process.standardError = output

        try process.run()
        let outData = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()

        // pgrep exits with 1 when no matching process exists.
        if process.terminationStatus == 1 {
            return ""
        }
        guard process.terminationStatus == 0 else {
            let err = String(data: outData, encoding: .utf8) ?? "unknown"
            throw ServerError.internalError("Failed to inspect running processes: \(err)")
        }

        return String(data: outData, encoding: .utf8) ?? ""
    }

    static func runPS() throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/ps")
        process.arguments = ["-ax", "-o", "pid=,comm=,args="]

        // Merge stderr into stdout to avoid dual-pipe backpressure stalls.
        let output = Pipe()
        process.standardOutput = output
        process.standardError = output

        try process.run()

        // Read while the process runs so a large process list cannot block exit.
        let outData = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()

        guard process.terminationStatus == 0 else {
            let err = String(data: outData, encoding: .utf8) ?? "unknown"
            throw ServerError.internalError("Failed to inspect running processes: \(err)")
        }

        return String(data: outData, encoding: .utf8) ?? ""
    }
}
