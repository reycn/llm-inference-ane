# ane-llm 设计说明（ANE + Gemma 小模型）

## 1. 目标

- 本地运行、CLI 启动、无 GUI。
- 使用 Apple Neural Engine（ANE）优先的 Core ML 推理路径承载 Gemma 小模型。
- 对外提供 OpenAI 兼容 `POST /v1/chat/completions` 接口，便于本地工具直接接入。
- 优先保证性能与稳定性：可控并发、超时保护、输入限制、可观测性。

## 2. 架构概览

- `ane-llm`（CLI）
  - 解析启动参数（host/port/backend/model 源/并发/超时等）。
  - 支持 `--model` 统一模型源：本地目录/文件或 Hugging Face（`hf://owner/repo[@revision]`）。
  - `coreml-gemma` 未显式传 `--model` 时，默认尝试 `~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit`。
  - 支持 `--conservative` 低功耗模式：按请求懒加载模型，5 分钟无请求自动卸载模型（可用 `--conservative-idle-ms` 调整）。
  - 组装推理引擎 + Chat 服务 + HTTP 服务并启动。
- `ANELLMServer`（核心库）
  - `HTTPServer`: 轻量 HTTP/1.1 服务（只保留必需能力，减少依赖）。
  - `ChatService`: OpenAI 请求协议校验、Prompt 组装、调用推理、返回标准响应。
  - `InferenceEngine` + `StreamingInferenceEngine` 协议：解耦协议层与底层推理/流式实现。
  - `CoreMLGemmaEngine`: 文本输入/输出 CoreML 后端。
  - `CoreMLGemmaKVEngine`: token 级高性能解码后端（KV cache + top-p 采样 + token 流式回调）。
  - `RequestGate + Timeout`: 并发与超时控制。

## 3. 推理后端设计

### 3.1 后端接口

- `InferenceEngine.generate(request) async throws -> GenerationResult`
- 输入：prompt、max_tokens、temperature、top_p、stop。
- 输出：文本、token 统计、结束原因。

### 3.2 CoreMLGemmaEngine（ANE）

- `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`。
- 当前实现采用“文本输入/文本输出”模型约定，适配常见封装好的 Gemma pipeline（例如将 tokenizer + decode 打包进 Core ML pipeline）。
- 可配置字段：
  - `inputFeature`（默认 `prompt`）
  - `outputFeature`（默认 `generated_text`）
  - 可选推理参数输入特征名（`max_tokens`、`temperature`、`top_p`）
- 模型懒加载：首个请求才加载，避免启动阻塞。
- 启动前模型解析：
  - 本地路径：支持目录或模型文件，自动扫描 `.mlmodelc/.mlpackage/.mlmodel`。
  - HF 路径：下载到本地缓存目录（默认 `~/.ane-llm/models`）后再扫描 CoreML 产物。

### 3.3 CoreMLGemmaKVEngine（ANE + KV Cache）

- 后端名：`coreml-gemma-kv`。
- 面向 token-level 模型（输入 `input_ids`、输出 `logits`）。
- 解码流程：
  - 首轮输入完整 prompt token 序列。
  - 后续仅输入增量 token（单 token 迭代），通过 KV cache session 维护上下文位置。
  - 采样采用温度 + top-p，支持 EOS 终止与 stop 序列截断。
- 支持流式 token 回调，直接对接 OpenAI SSE。

## 4. OpenAI 兼容接口

- `POST /v1/chat/completions`
- 输入兼容字段：
  - `model`、`messages`、`max_tokens`、`temperature`、`top_p`、`stream`
- `stream=true` 时使用 SSE (`text/event-stream`) 输出 chunk，兼容 OpenAI chunk 格式与 `[DONE]` 终止。
- 输出兼容：
  - `id/object/created/model/choices/usage`
  - `model` 字段由服务端模型配置文件推导（优先 `config.json` 等），不回显客户端请求覆盖值。

## 5. 稳定性与性能策略

- 并发门控：`maxConcurrentRequests`，防止模型过载导致抖动。
- 请求超时：每请求超时取消（默认 60s）。
- 输入边界：消息不能为空、消息条数限制、max_tokens 限制。
- 输出上限：支持 `--max-token` 设置服务端最大输出 token，超限请求直接拒绝。
- 统一错误映射：所有异常映射为结构化 JSON 错误。
- 单体依赖最小化：无三方网络依赖，降低运行时不确定性。
- 保守模式监测：低频轮询活动时间，请求到来才保留模型驻留，空闲超时自动释放模型内存占用。
- 单实例启动：启动时清理旧 `ane-llm` 进程，只保留当前实例，避免多实例争用资源。
- 端口冲突自恢复：监听端口被占用时自动提示并 `+1` 重试，最多连续尝试 3 个端口。

## 6. 测试策略

- 单元测试优先（无需真实模型）：
  - Prompt 组装正确性
  - OpenAI 请求->响应映射
  - HTTP 请求解析
  - 配置解析
  - 超时行为
- 集成测试（可选，本地手工）：
  - 启动服务后 `curl` 调用 `/health` 与 `/v1/chat/completions`

## 7. 运行方式

- 编译：`swift build -c release`
- 启动示例：
  - `swift run ane-llm --backend mock --port 8080`
  - `swift run ane-llm --backend coreml-gemma --port 8080`
  - `swift run ane-llm --backend coreml-gemma-kv --port 8080`
  - `swift run ane-llm --backend coreml-gemma --model /path/to/model-folder --port 8080`
  - `swift run ane-llm --backend coreml-gemma --model hf://owner/repo@main --port 8080`
  - `swift run ane-llm --backend coreml-gemma --conservative --port 8080`

## 8. 后续增强建议

- 增加 Prometheus 指标与请求级 tracing。
