# Infinite Fusion AI 项目说明

本目录承载「无限融合」的 AI 推理服务。当前代码基于 FormaSpace 的 `formaspace-inference` 项目，并保留 Hunyuan3D 上游代码、文档、`LICENSE` 与 `NOTICE`。

## 目标生成链路

```text
用户输入提示词
    ↓
无限融合文生图 Agent（智谱 CogView-3-Flash）
    ↓ 预览/确认 PNG 概念图
图生 3D 推理服务（当前已复制）
    ↓
GLB 模型 + 推理任务进度/中间预览
    ↓
无限融合 Web 三维场景
```

`inference_service` 的图生 3D 任务仍只接收 PNG/JPEG。独立的 `TextToImageAgent` 调用智谱 CogView-3-Flash 生成概念图；Agent 的唯一职责是文生图，不处理 3D 任务，也不具备其他外部工具。

Web 首屏提供提示词和示例灵感，先展示生成概念图供用户确认，再直接把 Data URL 交给已有 `startFromGeneratedImage(dataUrl)` 图生 3D/实时点云链路，不需要本地文件选择控件。

## 当前推理接口

- HTTP 默认监听：`127.0.0.1:8001`
- 任务提交：`POST /api/v1/tasks`（multipart，包含 `taskId`、`image` 和可选 `parameters`）
- 任务快照：`GET /api/v1/tasks/{taskId}`
- 中间点云：`GET /api/v1/tasks/{taskId}/previews/{version}`
- 最终模型：`GET /api/v1/tasks/{taskId}/result`（GLB）
- 实时任务事件：`/api/v1/tasks/{taskId}/events`（WebSocket）
- 服务访问使用 `INFERENCE_API_TOKEN` Bearer 令牌；真实令牌不可提交到仓库。
- 文生图内部接口：`POST /api/v1/images/generate`，仅 Java 服务通过 Bearer Token 调用。
- 融合提示词内部接口：`POST /api/v1/fusions/prompt`，请求 `{ "items": ["物品甲", "物品乙"] }`，由 `FusionPromptAgent` 调用 OpenCode Go 的 OpenAI 兼容对话接口，把 2~3 个物品融合成一条新提示词，仅 Java 服务通过 Bearer Token 调用。
- 动效方案内部接口：`POST /api/v1/animations/plan`，请求 `{ "prompt": "物品描述" }`，由 `AnimationAgent` 从 66 个动效预设中挑选 2~4 个，返回 `{ preset, effects: [{ id, intensity, speed }] }`，前端用程序化原语播放，不依赖骨骼。
- 最终模型：任务完成后由 `/api/v1/tasks/{taskId}/result` 返回 GLB；当前 mini 模型只输出几何，不含烘焙贴图。
- 文生图 Agent 使用 `ZHIPU_API_KEY` 调用 `https://open.bigmodel.cn/api/paas/v4/images/generations`，默认模型为 `cogview-3-flash`。智谱 API Key 只放在 AI 服务 `.env`，不进入浏览器和 Java。

详细请求协议、参数边界和服务启动方式参见 [`docs/inference-service-v1.md`](docs/inference-service-v1.md)。

## 本地启动

本项目根目录提供 Makefile：`make dev` 后台启动、`make status` 查看模型 readiness、`make logs` 跟踪日志、`make stop` 优雅停止。默认从 `~/.config/formaspace/inference.env` 读取本机推理令牌；Python 优先使用本项目 `.venv`，若不存在则复用相邻 FormaSpace 项目的 `.venv`。模型权重直接复用 Hugging Face 全局缓存，默认离线加载，不会重复下载。

首次启用文生图与融合：`cp .env.example .env`，在 `.env` 中填写 `ZHIPU_API_KEY`（CogView 文生图）和 `OPENAI_API_KEY`（OpenCode Go 融合提示词，默认 `OPENAI_AGENT_MODEL=deepseek-v4.1-flash`，请求发往 `https://opencode.ai/inference/go/openai/v1`）。Makefile 会自动载入项目 `.env`，也会载入本机的推理令牌配置。不要把 `.env` 提交到仓库。

## 仓库内容与复制边界

本次复制保留了模型推理代码、FormaSpace 的 HTTP/WebSocket 任务服务、测试、文档、脚本和上游许可文件。未复制源项目的 `.git`、`.venv`、`__pycache__`、`gradio_cache`、`*.egg-info` 和 `.DS_Store`；模型权重需按上游说明另行下载，不在仓库中。

## 许可注意

Hunyuan3D 的许可文件位于本目录 `LICENSE`，上游告知文件位于 `NOTICE`。该许可包含适用地域、分发告知及产品披露等要求；在部署、分发或对外提供服务前，应按原文核对并满足许可条款。请勿删除或覆盖上游许可和版权信息。

## 后续接入建议

1. 确定文生图模型与调用方式，形成独立的文本到图片服务契约。
2. 明确生成图片的确认/编辑流程，再创建图生 3D 任务，避免提示词修改导致无意重复推理。
3. 由业务后端保存任务状态、图片和 GLB；浏览器不直接持有 AI 服务令牌。
4. Web 前端分别呈现文生图、图生 3D、点云预览和最终模型加载状态。
