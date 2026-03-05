# lm-inference-ane

A lightweight, high-performance LLM inference server for macOS that leverages Apple Neural Engine (ANE) to run Gemma and other models locally. Provides an OpenAI-compatible API for seamless integration with existing tools and applications.

**[中文版本](./README.zh-CN.md)** | English

## Features

- 🚀 **High Performance**: Optimized Core ML inference with Apple Neural Engine support
- 🔌 **OpenAI Compatible**: Drop-in replacement for OpenAI API (`POST /v1/chat/completions`)
- 💻 **Local First**: Runs entirely on your Mac, no cloud dependency
- 🎯 **Multiple Backends**: Support for different inference engines (mock, coreml-gemma, coreml-gemma-kv)
- 📦 **Flexible Model Loading**: Load models from local paths or Hugging Face Hub
- ⚡ **Streaming Support**: Real-time token streaming via Server-Sent Events (SSE)
- 🛡️ **Stability Focus**: Built-in concurrency control, timeout protection, and error handling
- 💾 **Memory Efficient**: Optional conservative mode with automatic model unloading
- 🔍 **Observable**: Comprehensive health checks and request monitoring

## Requirements

- macOS 14.0 or later
- Swift 6.0 or later
- Optional: A Core ML Gemma model (`.mlmodelc` or `.mlmodel`)

## Installation

### Option 1: Build from source

```bash
git clone https://github.com/yourusername/ane-llm.git
cd ane-llm
swift build -c release
```

The executable will be available at `.build/release/ane-llm`.

### Option 2: Using as a Swift Package Dependency

Add to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/yourusername/ane-llm.git", branch: "main"),
],
targets: [
    .target(
        name: "YourTarget",
        dependencies: [
            .product(name: "ANELLMServer", package: "ane-llm"),
        ]
    ),
]
```

## Quick Start

### 1. Run with Mock Backend (No Model Required)

```bash
swift run ane-llm --backend mock --port 8080
```

Test the server:

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

### 2. Run with Core ML Gemma Backend

```bash
# Using default model location (~/.ane-llm/models/gemma-3n-E4B-it-lm-4bit)
swift run ane-llm --backend coreml-gemma --port 8080

# Or specify a custom model path
swift run ane-llm --backend coreml-gemma --model /path/to/model --port 8080

# Or load from Hugging Face
swift run ane-llm --backend coreml-gemma --model hf://owner/repo@main --port 8080
```

### 3. Run in Conservative Mode (On-Demand Loading)

```bash
# Model loads on first request, auto-unloads after 5 minutes of inactivity
swift run ane-llm --backend coreml-gemma --conservative --port 8080

# Custom idle timeout (in milliseconds)
swift run ane-llm --backend coreml-gemma --conservative --conservative-idle-ms 300000 --port 8080
```

## Usage Examples

### Basic Chat Completion

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3n",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is Swift?"}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9
  }'
```

### Streaming Response

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3n",
    "messages": [{"role": "user", "content": "Count to 5"}],
    "max_tokens": 100,
    "stream": true
  }'
```

Response will be Server-Sent Events (SSE) stream:

```
data: {"id":"...", "object":"chat.completion.chunk", "choices":[{"delta":{"content":"1"}}]}
data: {"id":"...", "object":"chat.completion.chunk", "choices":[{"delta":{"content":" "}}]}
...
data: [DONE]
```

### Health Check

```bash
curl http://localhost:8080/health
```

Response:

```json
{
  "status": "healthy",
  "backend": "coreml-gemma",
  "model": "gemma-3n-E4B-it-lm-4bit"
}
```

## Command-Line Options

```
USAGE: ane-llm [OPTIONS]

OPTIONS:
  --backend <backend>              Inference backend (default: mock)
                                   Supported: mock, coreml-gemma, coreml-gemma-kv
  --port <port>                    Server port (default: 8080)
  --host <host>                    Server host (default: 127.0.0.1)
  --model <path-or-url>            Model path or URL (HF: hf://owner/repo[@revision])
  --max-token <count>              Maximum output tokens per request (default: 2048)
  --max-concurrent-requests <count> Max concurrent requests (default: 4)
  --request-timeout-ms <ms>        Request timeout in milliseconds (default: 60000)
  --conservative                   Enable conservative mode (lazy load + auto-unload)
  --conservative-idle-ms <ms>      Idle timeout for conservative mode (default: 300000)
  --help                           Show help message
```

## Architecture

### Core Components

- **HTTPServer**: Lightweight HTTP/1.1 server implementing OpenAI API compatibility
- **ChatService**: Request validation, prompt assembly, and response formatting
- **InferenceEngine**: Abstract interface for different inference backends
- **CoreMLGemmaEngine**: Text-in/text-out Core ML inference with ANE optimization
- **CoreMLGemmaKVEngine**: Token-level inference with KV cache for efficient decoding
- **RequestGate**: Concurrency control and request queuing
- **ModelLifecycle**: Model loading, caching, and lifecycle management

### Inference Backends

#### Mock Backend

- For testing and development
- Returns pre-defined responses
- No model required

#### CoreMLGemmaEngine

- Full text input → text output inference
- Suitable for general-purpose tasks
- Simpler pipeline, easier to integrate

#### CoreMLGemmaKVEngine

- Token-level inference with KV cache
- Efficient streaming support
- Best performance for real-time chat

## Configuration

### Model Sources

#### Local Path

```bash
swift run ane-llm --backend coreml-gemma --model /path/to/model
```

Supports:

- Directory containing `.mlmodelc`/`.mlpackage`/`.mlmodel`
- Direct `.mlmodel` file path

#### Hugging Face Hub

```bash
swift run ane-llm --backend coreml-gemma --model hf://owner/repo@revision
```

Models are cached locally in `~/.ane-llm/models/`.

### Default Model Location

If no `--model` is specified with `coreml-gemma`, the server attempts to load from:

```
~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit
```

## API Reference

### POST /v1/chat/completions

Creates a chat completion, optionally streaming the response.

**Request:**

```json
{
  "model": "gemma-3n",
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"}
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": false
}
```

**Response (Non-streaming):**

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "gemma-3n",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Response text..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 50,
    "total_tokens": 70
  }
}
```

**Response (Streaming):**
Server-Sent Events stream with `text/event-stream` content type.

### GET /health

Health check endpoint.

**Response:**

```json
{
  "status": "healthy",
  "backend": "coreml-gemma",
  "model": "gemma-3n-E4B-it-lm-4bit"
}
```

## Testing

### Run Unit Tests

```bash
swift test
```

### Run IntegrationTests

Start the server and make requests:

```bash
# Terminal 1: Start server
swift run ane-llm --backend mock --port 8080

# Terminal 2: Test
./curl-debug.sh
```

## Development

### Project Structure

```
ane-llm/
├── Sources/
│   ├── ane-llm/              # CLI executable
│   └── ANELLMServer/         # Core library
│       ├── HTTPServer.swift
│       ├── ChatService.swift
│       ├── InferenceEngine.swift
│       ├── CoreMLGemmaEngine.swift
│       └── ...
├── Tests/
│   └── ANELLMServerTests/
├── docs/
│   └── DESIGN.md             # Detailed design documentation
└── README.md
```

### Building for Release

```bash
swift build -c release
```

The optimized binary is at `.build/release/ane-llm`.

### Debugging

```bash
# Run with debug logging
RUST_LOG=debug swift run ane-llm ...

# Use lldb debugger
swift build
lldb .build/debug/ane-llm
```

## Troubleshooting

### Port Already in Use

The server automatically retries with port+1 (up to 3 attempts). Or specify a different port:

```bash
swift run ane-llm --port 8081
```

### Model Not Found

If using Core ML backend without `--model`:

1. Ensure the default model path exists: `~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit`
2. Or explicitly specify: `--model /path/to/your/model`

### High Memory Usage

Use conservative mode to auto-unload the model:

```bash
swift run ane-llm --backend coreml-gemma --conservative
```

### Slow Inference

- Increase `--max-concurrent-requests` for better throughput
- Consider using `coreml-gemma-kv` backend for better streaming performance
- Ensure no other heavy applications are running

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with Swift and Core ML
- Inspired by OpenAI's API design
- Optimized for Apple Neural Engine

## Support

- 📚 Read the [Design Document](./docs/DESIGN.md) for architecture details
- 🐛 File issues for bugs or feature requests
- 💬 Discuss ideas in the discussions section

---

Made with ❤️ for the Apple development community
