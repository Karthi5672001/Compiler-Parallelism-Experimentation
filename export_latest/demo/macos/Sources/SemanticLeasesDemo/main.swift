// SemanticLeasesDemo — macOS Swift demo surface for the runtime.
//
// Spawns the C++ `contract_test` binary, runs the executor gate and
// (when a generated contract is present) a mixed workload, and
// brackets the whole demonstration in an os_signpost interval.
// Together with the runtime's own intervals (subsystem
// com.semantic-leases.runtime, category execute) this produces a
// complete signpost timeline in Instruments: Swift demo interval
// enclosing execute_region / submit / wait intervals from C++.
//
// Binary/contract discovery (first match wins):
//   SEMANTIC_LEASES_BIN / SEMANTIC_LEASES_CONTRACT env vars, then
//   CLI args, then paths relative to the current directory for the
//   standard repo layout (run from demo/macos/).

import Darwin
import Foundation
import os

let signposter = OSSignposter(subsystem: "com.semantic-leases.demo", category: "run")

func firstExisting(_ candidates: [String], requireExecutable: Bool = false) -> URL? {
    let fm = FileManager.default
    let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
    for candidate in candidates {
        // Resolve explicitly against the current directory: relative
        // file URLs are otherwise reinterpreted by Process.
        let url = URL(fileURLWithPath: candidate, relativeTo: cwd)
            .standardizedFileURL
        let ok = requireExecutable
            ? fm.isExecutableFile(atPath: url.path)
            : fm.fileExists(atPath: url.path)
        if ok { return url }
    }
    return nil
}

func findBinary() -> URL? {
    if let env = ProcessInfo.processInfo.environment["SEMANTIC_LEASES_BIN"], !env.isEmpty {
        return firstExisting([env], requireExecutable: true)
    }
    if CommandLine.arguments.count > 1 {
        return firstExisting([CommandLine.arguments[1]], requireExecutable: true)
    }
    return firstExisting([
        "../../semantic-leases-v5_16/contract_test",
        "../semantic-leases-v5_16/contract_test",
        "semantic-leases-v5_16/contract_test",
    ], requireExecutable: true)
}

func findContract() -> URL? {
    if let env = ProcessInfo.processInfo.environment["SEMANTIC_LEASES_CONTRACT"], !env.isEmpty {
        return firstExisting([env])
    }
    return firstExisting([
        "../../contract_from_llvm.json",
        "../contract_from_llvm.json",
        "contract_from_llvm.json",
    ])
}

struct RunResult {
    var status: Int32
    var output: String
}

func run(_ binary: URL, _ args: [String]) -> RunResult {
    let process = Process()
    process.executableURL = binary
    process.arguments = args
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    do {
        try process.run()
        process.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let text = String(data: data, encoding: .utf8) ?? ""
        return RunResult(status: process.terminationStatus, output: text)
    } catch {
        return RunResult(status: 127, output: "failed to launch: \(error)")
    }
}

let interval = signposter.beginInterval("contract_test_run")
defer { signposter.endInterval("contract_test_run", interval) }

print("Semantic Leases — Swift demo")
guard let binary = findBinary() else {
    print("contract_test binary not found.")
    print("Build it first:  make -C ../../semantic-leases-v5_16")
    print("Or set SEMANTIC_LEASES_BIN=/path/to/contract_test")
    exit(2)
}
print("binary: \(binary.path)")

let executor = run(binary, ["--executor-tests"])
let executorLine = executor.output.split(separator: "\n").last.map(String.init) ?? ""
print("executor: \(executorLine)")
if executor.status != 0 {
    print(executor.output)
    exit(executor.status)
}

if let contract = findContract() {
    let workload = run(binary, ["200000", "mixed", contract.path])
    let verdict = workload.output.split(separator: "\n").first { $0.contains("Result correct") }
    print("workload (200k mixed): \(verdict ?? "no verdict line")")
    if workload.status != 0 {
        print(workload.output)
        exit(workload.status)
    }
} else {
    print("contract not found — run `make -C ../../semantic-leases-v5_16 gate` first")
    print("to generate contract_from_llvm.json for the workload demo.")
}
print("demo OK")
exit(0)
