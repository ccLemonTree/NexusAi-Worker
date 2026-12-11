# NexusAi Worker

无状态图片推理 Worker。它只接收 HTTP 推理请求并返回结果，**不消费或生产 Kafka 消息**。

Kafka 的消费、调度、结果发布和 offset 提交由 [NexusAi-Dispatcher](https://github.com/ccLemonTree/nexusai-dispatcher) 负责。旧版直连 HTTP 服务仍保留在 `NexusAi` 项目中。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 存活检查 |
| `GET` | `/ready` | 就绪检查；摘流时返回 `503` |
| `POST` | `/process` | 执行一条推理任务 |

`POST /process` 必须包含：

- `Authorization: Bearer <WORKER_AUTH_TOKEN>`
- `X-Task-ID: <topic>:<partition>:<offset>`
- JSON 请求体

Worker 达到 `WORKER_MAX_CONCURRENT` 时返回 `429`；优雅退出时先将 `/ready` 变为 `503`，等待在途请求完成后退出。每个响应带有 `X-Worker-ID`、`X-Worker-Weight` 和 `X-Worker-Max-Concurrent`，供 Dispatcher 做最少连接调度。

## 本地运行

```bash
cp .env.example .env
# 按实际环境填写 .env，勿提交其中的密钥。
python -m pip install -r requirements.txt
python worker_main.py
```

服务默认监听 `0.0.0.0:8080`。运行前需保证 Triton、Milvus、VLM、EOS 等依赖可达。

## Docker Compose

一张 GPU 对应一个 Triton 和一个 Worker；默认 Compose 提供四组服务。

```bash
cp .env.example .env
docker compose --env-file .env -f docker-compose.yml -f docker-compose.multihost.yml config
docker compose --env-file .env -f docker-compose.yml -f docker-compose.multihost.yml up -d
```

多机部署时，每台服务器运行同一份 Compose，并让 Dispatcher 的 `WORKER_ENDPOINTS` 指向各服务器公开的 `8081` 至 `8084` 端口。

只构建镜像：

```bash
docker build -t nexusai-inference:local .
```

## 关键配置

| 变量 | 说明 |
| --- | --- |
| `WORKER_AUTH_TOKEN` | Dispatcher 与 Worker 共享的请求密钥，必填 |
| `WORKER_MAX_CONCURRENT` | 单个 Worker 最大在途推理数 |
| `WORKER_TIMING_SECONDS` | 诊断日志采样时长（默认 0 关闭，最多 180 秒）；建议只给一个 Worker 注入 |
| `WORKER_CAPACITY_WEIGHT_N` | 第 N 张 GPU 对应 Worker 的相对吞吐权重 |
| `TRITON_SERVER` | 当前 Worker 对应 Triton 的 gRPC 地址 |
| `MILVUS_CLIENT` | Milvus HTTP 地址 |
| `VLLM_BASE_URL` / `RERANKER_URL` | 大模型与重排序服务地址 |
| `EOS_ACCESS_KEY` / `EOS_SECRET_KEY` | 对象存储访问凭据 |

完整变量模板见 [`.env.example`](.env.example)。

诊断时可仅在目标 Worker 的 Compose 服务 `environment` 中加
`WORKER_TIMING_SECONDS: "180"`。首个被接收的任务开启一次采样窗口，
每 4 个任务抽 1 个，窗口结束后不再接纳样本，额外保留 30 秒追踪超时后的同步工作。
用 `docker logs <worker> 2>&1 | grep worker_timing` 查看结构化日志。
同一 `trace_id` 下用 `span_id` / `parent_id` 关联并行阶段，不能将并行耗时直接求和。
`queue_ms` 是线程池提交到执行的等待，`elapsed_ms` 是阶段耗时。
诊断事件在窗口结束后异步输出，`sampling_started.start_unix` 是实际采样起点，
不是写日志的时间。同步阶段的 `thread_cpu_ms` 只计当前线程 CPU，不含原生子线程或
服务端 CPU；跨 `await` 的阶段只记墙钟。若 `sampling_stopped.dropped` 非零，表示事件缓冲已满。
本地 JPEG 单独记录 `file_read` 和 `image_decode`；其他本地格式记录读取与解码合计。
`model_timeout` 记录当时活跃阶段，`after_timeout` 标出超时后仍在执行的工作。
日志不新增设备 ID、图片路径、消息体或凭据。

## 校验

```bash
python -m unittest tests.test_inference_server tests.test_worker_project_boundary
python -m compileall inference api tools utils worker_main.py
```
