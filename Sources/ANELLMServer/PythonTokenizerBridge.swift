import Foundation
import Darwin

public final class PythonTokenizerBridge: @unchecked Sendable {
    private let modelPath: String
    private let lock = NSLock()
    private let debugEnabled = ProcessInfo.processInfo.environment["ANE_DEBUG"] == "1"

    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var stderrHandle: FileHandle?
    private var stdoutBuffer = Data()
    private var stderrBuffer = Data()
    private var requestID: Int = 0
    private let ioTimeoutMs: Int = 15_000

    public init(modelPath: String) {
        self.modelPath = modelPath
    }

    deinit {
        shutdown()
    }

    public func encode(_ text: String, addSpecialTokens: Bool = true) throws -> [Int] {
        let response = try request(op: "encode", payload: [
            "text": text,
            "add_special_tokens": addSpecialTokens,
        ])

        guard let tokenValues = response["token_ids"] as? [Any] else {
            throw ServerError.internalError("Tokenizer encode response is missing token_ids")
        }

        return tokenValues.compactMap(intFromJSON)
    }

    public func decode(_ tokenIDs: [Int], skipSpecialTokens: Bool = false) throws -> String {
        let response = try request(op: "decode", payload: [
            "token_ids": tokenIDs,
            "skip_special_tokens": skipSpecialTokens,
        ])
        guard let text = response["text"] as? String else {
            throw ServerError.internalError("Tokenizer decode response is missing text")
        }
        return text
    }

    public func specialTokenIDs() throws -> (eos: Set<Int>, bos: Int?) {
        let response = try request(op: "special_tokens", payload: [:])

        let eosRaw = response["eos_token_id"]
        let eos: Set<Int>
        if let value = intFromJSON(eosRaw) {
            eos = [value]
        } else if let list = eosRaw as? [Any] {
            eos = Set(list.compactMap(intFromJSON))
        } else {
            eos = []
        }

        let bos = intFromJSON(response["bos_token_id"])
        return (eos: eos, bos: bos)
    }

    public func tokenID(forToken token: String) throws -> Int? {
        let response = try request(op: "token_to_id", payload: ["token": token])
        return intFromJSON(response["token_id"])
    }

    public func vocabSize() throws -> Int? {
        let response = try request(op: "vocab_size", payload: [:])
        return intFromJSON(response["vocab_size"])
    }

    public func shutdown() {
        lock.lock()
        defer { lock.unlock() }

        if let process, process.isRunning {
            process.terminate()
            process.waitUntilExit()
        }

        process = nil
        stdinHandle = nil
        stdoutHandle = nil
        stderrHandle = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
        stderrBuffer.removeAll(keepingCapacity: false)
    }

    private func request(op: String, payload: [String: Any]) throws -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }

        try startIfNeededLocked()

        guard let stdinHandle, let stdoutHandle else {
            throw ServerError.internalError("Tokenizer process pipes are not available")
        }

        requestID += 1
        var request: [String: Any] = payload
        request["id"] = requestID
        request["op"] = op
        debug("request.begin op=\(op) id=\(requestID)")
        let t0 = Date()

        let requestData = try JSONSerialization.data(withJSONObject: request)
        stdinHandle.write(requestData)
        stdinHandle.write(Data([0x0A]))

        let response = try readJSONLineLocked(from: stdoutHandle, timeoutMs: ioTimeoutMs)
        debug("request.end op=\(op) id=\(requestID) elapsed_ms=\(Int(Date().timeIntervalSince(t0) * 1_000))")
        if let ok = response["ok"] as? Bool, !ok {
            let errorText = (response["error"] as? String) ?? "unknown tokenizer error"
            throw ServerError.internalError("Tokenizer error: \(errorText)")
        }
        return response
    }

    private func startIfNeededLocked() throws {
        if let process, process.isRunning {
            return
        }

        let process = Process()
        let pythonExecutable = (ProcessInfo.processInfo.environment["ANE_PYTHON"] ?? "python3").trimmingCharacters(in: .whitespacesAndNewlines)
        if pythonExecutable.contains("/") {
            process.executableURL = URL(fileURLWithPath: pythonExecutable)
            process.arguments = ["-u", "-c", Self.pythonBridgeScript, modelPath]
        } else {
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            process.arguments = [pythonExecutable, "-u", "-c", Self.pythonBridgeScript, modelPath]
        }
        var env = ProcessInfo.processInfo.environment
        if env["ANE_TOKENIZER_BACKEND"] == nil {
            env["ANE_TOKENIZER_BACKEND"] = "tokenizers"
        }
        if env["PYTHONUNBUFFERED"] == nil {
            env["PYTHONUNBUFFERED"] = "1"
        }
        if env["TRANSFORMERS_OFFLINE"] == nil {
            env["TRANSFORMERS_OFFLINE"] = "1"
        }
        if env["HF_HUB_OFFLINE"] == nil {
            env["HF_HUB_OFFLINE"] = "1"
        }
        process.environment = env
        debug("process.start \(pythonExecutable) -u -c <bridge> \(modelPath)")

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        try process.run()

        self.process = process
        stdinHandle = stdinPipe.fileHandleForWriting
        stdoutHandle = stdoutPipe.fileHandleForReading
        stderrHandle = stderrPipe.fileHandleForReading
        stdoutBuffer.removeAll(keepingCapacity: false)
        stderrBuffer.removeAll(keepingCapacity: false)

        guard let stdoutHandle else {
            throw ServerError.internalError("Tokenizer stdout handle is unavailable")
        }
        let handshake = try readJSONLineLocked(from: stdoutHandle, timeoutMs: ioTimeoutMs)
        debug("process.handshake \(handshake)")
        let ok = handshake["ready"] as? Bool ?? false
        if !ok {
            let errorText = (handshake["error"] as? String) ?? "tokenizer init failed"
            throw ServerError.internalError("Tokenizer init failed: \(errorText)")
        }
    }

    private func readJSONLineLocked(from handle: FileHandle, timeoutMs: Int) throws -> [String: Any] {
        let deadline = Date().addingTimeInterval(Double(timeoutMs) / 1000.0)
        let stdoutFD = handle.fileDescriptor
        let stderrFD = stderrHandle?.fileDescriptor

        while Date() < deadline {
            if let newlineIndex = stdoutBuffer.firstIndex(of: 0x0A) {
                let lineData = stdoutBuffer.prefix(upTo: newlineIndex)
                stdoutBuffer.removeSubrange(...newlineIndex)
                guard !lineData.isEmpty else {
                    continue
                }

                if let object = try? JSONSerialization.jsonObject(with: lineData),
                   let json = object as? [String: Any] {
                    return json
                }
                // Some tokenizer stacks print startup hints on stdout; ignore non-JSON lines.
                stderrBuffer.append(lineData)
                stderrBuffer.append(Data("\n".utf8))
                continue
            }

            var pollfds: [pollfd] = [pollfd(fd: stdoutFD, events: Int16(POLLIN | POLLHUP | POLLERR), revents: 0)]
            if let stderrFD {
                pollfds.append(pollfd(fd: stderrFD, events: Int16(POLLIN | POLLHUP | POLLERR), revents: 0))
            }

            let rc = poll(&pollfds, nfds_t(pollfds.count), 50)
            if rc > 0 {
                for pfd in pollfds {
                    guard pfd.revents != 0 else { continue }
                    if pfd.fd == stdoutFD {
                        if let data = readFromFD(stdoutFD), !data.isEmpty {
                            stdoutBuffer.append(data)
                        }
                    } else if let stderrFD, pfd.fd == stderrFD {
                        if let data = readFromFD(stderrFD), !data.isEmpty {
                            stderrBuffer.append(data)
                        }
                    }
                }
            } else if rc < 0 {
                // Interrupted by signal, retry.
            }

            if let process, !process.isRunning, stdoutBuffer.isEmpty {
                let stderrText = String(data: stderrBuffer, encoding: .utf8) ?? ""
                throw ServerError.internalError("Tokenizer process exited unexpectedly. \(stderrText)")
            }
        }
        let stderrText = String(data: stderrBuffer, encoding: .utf8) ?? ""
        throw ServerError.timeout("Tokenizer bridge timeout after \(timeoutMs)ms. \(stderrText)")
    }

    private func readFromFD(_ fd: Int32) -> Data? {
        var buffer = [UInt8](repeating: 0, count: 4096)
        let n = Darwin.read(fd, &buffer, buffer.count)
        if n > 0 {
            return Data(buffer.prefix(Int(n)))
        }
        if n == 0 {
            return Data()
        }
        if errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR {
            return Data()
        }
        return nil
    }

    private func debug(_ message: String) {
        guard debugEnabled else { return }
        fputs("[tokenizer] \(message)\n", stderr)
    }

    private func intFromJSON(_ value: Any?) -> Int? {
        switch value {
        case let v as Int:
            return v
        case let v as NSNumber:
            return v.intValue
        case let v as String:
            return Int(v)
        default:
            return nil
        }
    }

    private static let pythonBridgeScript = #"""
import json
import os
import sys

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

if len(sys.argv) < 2:
    emit({"ready": False, "error": "missing model path"})
    sys.exit(1)

model_path = sys.argv[1]

class TokenizerWrapper:
    def encode(self, text, add_special_tokens):
        raise NotImplementedError

    def decode(self, token_ids, skip_special_tokens):
        raise NotImplementedError

    def eos_token_id(self):
        return None

    def bos_token_id(self):
        return None

    def token_to_id(self, token):
        return None

    def vocab_size(self):
        return None

class TransformersWrapper(TokenizerWrapper):
    def __init__(self, model_path):
        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )

    def encode(self, text, add_special_tokens):
        return self._tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids, skip_special_tokens):
        return self._tok.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def eos_token_id(self):
        return self._tok.eos_token_id

    def bos_token_id(self):
        return self._tok.bos_token_id

    def token_to_id(self, token):
        try:
            token_id = self._tok.convert_tokens_to_ids(token)
        except Exception:
            return None
        if isinstance(token_id, list):
            return int(token_id[0]) if len(token_id) == 1 else None
        if token_id is None:
            return None
        try:
            val = int(token_id)
        except Exception:
            return None
        unk = self._tok.unk_token_id
        if unk is not None and val == int(unk):
            return None
        return val

    def vocab_size(self):
        try:
            return int(self._tok.vocab_size)
        except Exception:
            try:
                return int(len(self._tok))
            except Exception:
                return None

class TokenizersJSONWrapper(TokenizerWrapper):
    def __init__(self, model_path):
        from tokenizers import Tokenizer
        tok_json = os.path.join(model_path, "tokenizer.json")
        if not os.path.exists(tok_json):
            raise RuntimeError("tokenizer.json not found")
        self._tok = Tokenizer.from_file(tok_json)
        self._eos_id, self._bos_id = self._load_special_ids(model_path)

    def _load_special_ids(self, model_path):
        eos = None
        bos = None
        cfg_path = os.path.join(model_path, "tokenizer_config.json")
        if not os.path.exists(cfg_path):
            return eos, bos
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            return eos, bos

        def as_int(v):
            if isinstance(v, bool):
                return None
            if isinstance(v, int):
                return int(v)
            if isinstance(v, str) and v.isdigit():
                return int(v)
            return None

        def token_content(v):
            if isinstance(v, str):
                return v
            if isinstance(v, dict):
                c = v.get("content")
                if isinstance(c, str):
                    return c
            return None

        eos = as_int(cfg.get("eos_token_id"))
        bos = as_int(cfg.get("bos_token_id"))
        eos_tok = token_content(cfg.get("eos_token"))
        bos_tok = token_content(cfg.get("bos_token"))
        if eos is None and eos_tok:
            eos = self._tok.token_to_id(eos_tok)
        if bos is None and bos_tok:
            bos = self._tok.token_to_id(bos_tok)
        return eos, bos

    def encode(self, text, add_special_tokens):
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, token_ids, skip_special_tokens):
        return self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def eos_token_id(self):
        return self._eos_id

    def bos_token_id(self):
        return self._bos_id

    def token_to_id(self, token):
        try:
            return self._tok.token_to_id(token)
        except Exception:
            return None

    def vocab_size(self):
        try:
            return int(self._tok.get_vocab_size(with_added_tokens=True))
        except Exception:
            return None

errors = []
tokenizer = None
resolved_backend = None
selected_backend = os.environ.get("ANE_TOKENIZER_BACKEND", "auto").strip().lower()
if selected_backend not in ("auto", "tokenizers", "transformers"):
    selected_backend = "auto"

backend_order = []
if selected_backend == "tokenizers":
    backend_order = ["tokenizers", "transformers"]
elif selected_backend == "transformers":
    backend_order = ["transformers", "tokenizers"]
else:
    # tokenizers.json is usually the fastest and avoids heavy transformers init path.
    backend_order = ["tokenizers", "transformers"]

for backend in backend_order:
    if tokenizer is not None:
        break
    try:
        if backend == "tokenizers":
            tokenizer = TokenizersJSONWrapper(model_path)
            resolved_backend = "tokenizers"
        elif backend == "transformers":
            tokenizer = TransformersWrapper(model_path)
            resolved_backend = "transformers"
    except Exception as e:
        errors.append(f"{backend} backend failed: {e}")

if tokenizer is None:
    install_hint = "python3 -m pip install --user 'transformers>=4.40' 'tokenizers>=0.15' sentencepiece"
    emit({
        "ready": False,
        "error": "tokenizer backend unavailable; install dependencies with: " + install_hint + " | " + " | ".join(errors),
    })
    sys.exit(1)

emit({"ready": True, "backend": resolved_backend})

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    try:
        req = json.loads(raw)
    except Exception as e:
        emit({"ok": False, "error": f"invalid json: {e}"})
        continue

    op = req.get("op")
    req_id = req.get("id")

    try:
        if op == "encode":
            text = req.get("text", "")
            add_special_tokens = bool(req.get("add_special_tokens", True))
            token_ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
            emit({"id": req_id, "ok": True, "token_ids": token_ids})
            continue

        if op == "decode":
            token_ids = req.get("token_ids", [])
            skip_special_tokens = bool(req.get("skip_special_tokens", False))
            text = tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
            emit({"id": req_id, "ok": True, "text": text})
            continue

        if op == "special_tokens":
            emit({
                "id": req_id,
                "ok": True,
                "eos_token_id": tokenizer.eos_token_id(),
                "bos_token_id": tokenizer.bos_token_id(),
            })
            continue

        if op == "token_to_id":
            token = req.get("token", "")
            token_id = tokenizer.token_to_id(token)
            emit({"id": req_id, "ok": True, "token_id": token_id})
            continue

        if op == "vocab_size":
            emit({"id": req_id, "ok": True, "vocab_size": tokenizer.vocab_size()})
            continue

        emit({"id": req_id, "ok": False, "error": f"unsupported op: {op}"})
    except Exception as e:
        emit({"id": req_id, "ok": False, "error": str(e)})
"""#
}
