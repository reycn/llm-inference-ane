# lm-inference-ane

一个轻量级、高性能的 macOS 本地 LLM 推理服务器，充分利用 Apple Neural Engine (ANE) 运行 Gemma 等模型。提供与 OpenAI 兼容的 API，可无缝集成到现有工具和应用中。

**English** | [中文版本](./README.zh-CN.md)

## 特性

- 🚀 **高性能推理**: 优化的 Core ML 推理，充分利用 Apple Neural Engine
- 🔌 **OpenAI 兼容**: 直接替代 OpenAI API (`POST /v1/chat/completions`)
- 💻 **本地优先**: 完全在 Mac 本地运行，无云依赖
- 🎯 **多推理后端**: 支持多种推理引擎 (mock、coreml-gemma、coreml-gemma-kv)
- 📦 **灵活加载**: 支持本地路径或 Hugging Face Hub 加载模型
- ⚡ **流式输出**: 支持 Server-Sent Events (SSE) 实时 token 流
- 🛡️ **稳定性优先**: 内置并发控制、超时保护和错误处理
- 💾 **节省内存**: 可选的保守模式，支持自动卸载空闲模型
- 🔍 **可观测性**: 完整的健康检查和请求监控

## 系统需求

- macOS 14.0 或更高版本
- Swift 6.0 或更高版本
- 可选：一个 Core ML Gemma 模型 (`.mlmodelc` 或 `.mlmodel`)

## 安装

### 方式一：从源码编译

```bash
git clone https://github.com/yourusername/ane-llm.git
cd ane-llm
swift build -c release
```

执行文件位于 `.build/release/ane-llm`。

### 方式二：作为 Swift Package 依赖

在 `Package.swift` 中添加：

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

## 快速开始

### 1. 使用 Mock 后端（无需模型）

```bash
swift run ane-llm --backend mock --port 8080
```

测试服务器：

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock",
    "messages": [{"role": "user", "content": "你好！"}],
    "max_tokens": 100
  }'
```

### 2. 使用 Core ML Gemma 后端

```bash
# 使用默认模型位置 (~/.ane-llm/models/gemma-3n-E4B-it-lm-4bit)
swift run ane-llm --backend coreml-gemma --port 8080

# 或指定自定义模型路径
swift run ane-llm --backend coreml-gemma --model /path/to/model --port 8080

# 或从 Hugging Face 加载
swift run ane-llm --backend coreml-gemma --model hf://owner/repo@main --port 8080
```

### 3. 保守模式运行（按需加载）

```bash
# 模型在首次请求时加载，5分钟无请求后自动卸载
swift run ane-llm --backend coreml-gemma --conservative --port 8080

# 自定义空闲超时时间（毫秒）
swift run ane-llm --backend coreml-gemma --conservative --conservative-idle-ms 300000 --port 8080
```

## 使用示例

### 基础聊天完成

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3n",
    "messages": [
      {"role": "system", "content": "你是一个有用的助手。"},
      {"role": "user", "content": "什么是 Swift？"}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9
  }'
```

### 流式输出

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3n",
    "messages": [{"role": "user", "content": "数一下 1 到 5"}],
    "max_tokens": 100,
    "stream": true
  }'
```

响应为 Server-Sent Events (SSE) 流：

```
data: {"id":"...", "object":"chat.completion.chunk", "choices":[{"delta":{"content":"1"}}]}
data: {"id":"...", "object":"chat.completion.chunk", "choices":[{"delta":{"content":" "}}]}
...
data: [DONE]
```

### 健康检查

```bash
curl http://localhost:8080/health
```

响应：

```json
{
  "status": "healthy",
  "backend": "coreml-gemma",
  "model": "gemma-3n-E4B-it-lm-4bit"
}
```

## 命令行选项

```
使用: ane-llm [选项]

选项:
  --backend <backend>               推理后端 (默认: mock)
                                    支持: mock, coreml-gemma, coreml-gemma-kv
  --port <port>                     服务器端口 (默认: 8080)
  --host <host>                     服务器主机 (默认: 127.0.0.1)
  --model <路径或URL>               模型路径或 URL (HF: hf://owner/repo[@revision])
  --max-token <数量>                每个请求的最大输出 token 数 (默认: 2048)
  --max-concurrent-requests <数量>  最大并发请求数 (默认: 4)
  --request-timeout-ms <ms>         请求超时时间（毫秒）(默认: 60000)
  --conservative                    启用保守模式（懒加载+自动卸载）
  --conservative-idle-ms <ms>       保守模式下的空闲超时（毫秒）(默认: 300000)
  --help                            显示帮助信息
```

## 架构

### 核心组件

- **HTTPServer**: 轻量级 HTTP/1.1 服务器，实现 OpenAI API 兼容
- **ChatService**: 请求验证、提示词组装和响应格式化
- **InferenceEngine**: 不同推理后端的抽象接口
- **CoreMLGemmaEngine**: 文本输入/输出的 Core ML 推理，支持 ANE 优化
- **CoreMLGemmaKVEngine**: Token 级别的推理，支持 KV 缓存高效解码
- **RequestGate**: 并发控制和请求队列管理
- **ModelLifecycle**: 模型加载、缓存和生命周期管理

### 推理后端

#### Mock 后端

- 用于测试和开发
- 返回预定义响应
- 无需模型

#### CoreMLGemmaEngine

- 完整的文本输入 → 文本输出推理
- 适合通用任务
- 管道简单，易于集成

#### CoreMLGemmaKVEngine

- 支持 KV 缓存的 Token 级推理
- 高效的流式输出支持
- 实时聊天场景最佳性能

## 配置

### 模型来源

#### 本地路径

```bash
swift run ane-llm --backend coreml-gemma --model /path/to/model
```

支持：

- 包含 `.mlmodelc`/`.mlpackage`/`.mlmodel` 的目录
- 直接的 `.mlmodel` 文件路径

#### Hugging Face Hub

```bash
swift run ane-llm --backend coreml-gemma --model hf://owner/repo@revision
```

模型将缓存在本地 `~/.ane-llm/models/`。

### 默认模型位置

使用 `coreml-gemma` 时，如果不指定 `--model`，服务器将尝试从以下位置加载：

```
~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit
```

## API 参考

### POST /v1/chat/completions

创建聊天完成，可以选择流式输出。

**请求:**

```json
{
  "model": "gemma-3n",
  "messages": [
    {"role": "system", "content": "你是有用的助手。"},
    {"role": "user", "content": "你好"}
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": false
}
```

**响应（非流式）:**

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
        "content": "响应文本..."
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

**响应（流式）:**
Server-Sent Events 流，Content-Type 为 `text/event-stream`。

### GET /health

健康检查端点。

**响应:**

```json
{
  "status": "healthy",
  "backend": "coreml-gemma",
  "model": "gemma-3n-E4B-it-lm-4bit"
}
```

## 测试

### 运行单元测试

```bash
swift test
```

### 运行集成测试

启动服务器并发送请求：

```bash
# 终端 1：启动服务器
swift run ane-llm --backend mock --port 8080

# 终端 2：测试
./curl-debug.sh
```

## 开发

### 项目结构

```
ane-llm/
├── Sources/
│   ├── ane-llm/              # CLI 可执行文件
│   └── ANELLMServer/         # 核心库
│       ├── HTTPServer.swift
│       ├── ChatService.swift
│       ├── InferenceEngine.swift
│       ├── CoreMLGemmaEngine.swift
│       └── ...
├── Tests/
│   └── ANELLMServerTests/
├── docs/
│   └── DESIGN.md             # 详细设计文档
└── README.md
```

### 发布版本编译

```bash
swift build -c release
```

优化后的二进制文件位于 `.build/release/ane-llm`。

### 调试

```bash
# 运行调试日志
RUST_LOG=debug swift run ane-llm ...

# 使用 lldb 调试器
swift build
lldb .build/debug/ane-llm
```

## 故障排除

### 端口已被占用

服务器会自动重试 port+1（最多 3 次尝试）。或指定不同的端口：

```bash
swift run ane-llm --port 8081
```

### 找不到模型

使用 Core ML 后端而不指定 `--model` 时：

1. 确保默认模型路径存在：`~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit`
2. 或明确指定：`--model /path/to/your/model`

### 内存占用过高

使用保守模式来自动卸载模型：

```bash
swift run ane-llm --backend coreml-gemma --conservative
```

### 推理速度缓慢

- 增加 `--max-concurrent-requests` 以提高吞吐量
- 考虑使用 `coreml-gemma-kv` 后端以获得更好的流式性能
- 确保没有其他重型应用程序运行

## 贡献

欢迎贡献！请：

1. Fork 本仓库
2. 创建功能分支
3. 为新功能添加测试
4. 提交 Pull Request

## 许可证

本项目采用 MIT 许可证 - 详见 LICENSE 文件。

## 致谢

- 使用 Swift 和 Core ML 构建
- 灵感来自 OpenAI 的 API 设计
- 针对 Apple Neural Engine 优化

## 支持

- 📚 阅读[设计文档](./docs/DESIGN.md)了解架构细节
- 🐛 为 bug 或功能请求提交 Issue
- 💬 在讨论区分享想法

---

由 Apple 开发者社区倾心打造 ❤️
