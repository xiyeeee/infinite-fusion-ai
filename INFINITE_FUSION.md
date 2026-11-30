# Infinite Fusion AI 项目说明

本目录承载「无限融合」的 AI 推理服务。当前代码基于 FormaSpace 的 `formaspace-inference` 项目，并保留 Hunyuan3D 上游代码、文档、`LICENSE` 与 `NOTICE`。

## 目标生成链路

```text
用户输入提示词
    ↓
文生图服务（待接入）
    ↓ 生成并确认概念图
图生 3D 推理服务（当前已复制）
    ↓
GLB 模型 + 推理任务进度/中间预览
    ↓
无限融合 Web 三维场景
```

当前的 `inference_service` 是**图生 3D**服务，接收 PNG/JPEG 图片并生成 GLB；它不等同于文生图服务。旧版 `api_server.py` 中保留有文本相关路径，但其文生图管线初始化已被注释，不能视作已可用的文生图能力。因此后续需要单独选定并接入文生图模型/服务，再将生成图片交给本服务。

Web 已有实时点云视口及内置演示图片入口；接入文生图后，由生成图结果直接调用前端 `startFromGeneratedImage(dataUrl)`，不需要本地文件选择控件。

## 当前推理接口

- HTTP 默认监听：`127.0.0.1:8001`
- 任务提交：`POST /api/v1/tasks`（multipart，包含 `taskId`、`image` 和可选 `parameters`）
- 任务快照：`GET /api/v1/tasks/{taskId}`
- 中间点云：`GET /api/v1/tasks/{taskId}/previews/{version}`
- 最终模型：`GET /api/v1/tasks/{taskId}/result`（GLB）
- 实时任务事件：`/api/v1/tasks/{taskId}/events`（WebSocket）
- 服务访问使用 `INFERENCE_API_TOKEN` Bearer 令牌；真实令牌不可提交到仓库。

详细请求协议、参数边界和服务启动方式参见 [`docs/inference-service-v1.md`](docs/inference-service-v1.md)。

## 本地启动

本项目根目录提供 Makefile：`make dev` 后台启动、`make status` 查看模型 readiness、`make logs` 跟踪日志、`make stop` 优雅停止。默认从 `~/.config/formaspace/inference.env` 读取本机推理令牌；Python 优先使用本项目 `.venv`，若不存在则复用相邻 FormaSpace 项目的 `.venv`。模型权重直接复用 Hugging Face 全局缓存，默认离线加载，不会重复下载。

## 仓库内容与复制边界

本次复制保留了模型推理代码、FormaSpace 的 HTTP/WebSocket 任务服务、测试、文档、脚本和上游许可文件。未复制源项目的 `.git`、`.venv`、`__pycache__`、`gradio_cache`、`*.egg-info` 和 `.DS_Store`；模型权重需按上游说明另行下载，不在仓库中。

## 许可注意

Hunyuan3D 的许可文件位于本目录 `LICENSE`，上游告知文件位于 `NOTICE`。该许可包含适用地域、分发告知及产品披露等要求；在部署、分发或对外提供服务前，应按原文核对并满足许可条款。请勿删除或覆盖上游许可和版权信息。

## 后续接入建议

1. 确定文生图模型与调用方式，形成独立的文本到图片服务契约。
2. 明确生成图片的确认/编辑流程，再创建图生 3D 任务，避免提示词修改导致无意重复推理。
3. 由业务后端保存任务状态、图片和 GLB；浏览器不直接持有 AI 服务令牌。
4. Web 前端分别呈现文生图、图生 3D、点云预览和最终模型加载状态。
