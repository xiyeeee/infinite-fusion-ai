SHELL := /bin/bash

PROJECT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PYTHON ?= $(shell if [ -x "$(PROJECT_DIR)/.venv/bin/python" ]; then printf '%s' "$(PROJECT_DIR)/.venv/bin/python"; elif [ -x "$(PROJECT_DIR)/../../FormaSpace/formaspace-inference/.venv/bin/python" ]; then printf '%s' "$(PROJECT_DIR)/../../FormaSpace/formaspace-inference/.venv/bin/python"; else command -v python3; fi)
HOST ?= 127.0.0.1
PORT ?= 8001
ENV_FILE ?= $(HOME)/.config/formaspace/inference.env
LOCAL_ENV_FILE ?= $(PROJECT_DIR)/.env
RUNTIME_DIR ?= $(HOME)/.cache/infinite-fusion-ai
PID_FILE := $(RUNTIME_DIR)/inference-server.pid
LOG_FILE := $(RUNTIME_DIR)/inference-server.log

INFERENCE_DEVICE ?= mps
INFERENCE_STORAGE_ROOT ?= $(HOME)/.infinite-fusion/inference-tasks
HF_HUB_OFFLINE ?= 1
PYTORCH_ENABLE_MPS_FALLBACK ?= 1

export INFERENCE_API_TOKEN INFERENCE_DEVICE INFERENCE_STORAGE_ROOT
export HF_HUB_OFFLINE PYTORCH_ENABLE_MPS_FALLBACK

.PHONY: help dev stop status logs

help:
	@printf '%s\n' \
	  'make dev    后台启动 Python 实时点云推理服务' \
	  'make status 查看服务进程和 readiness' \
	  'make logs   跟踪服务日志' \
	  'make stop   优雅停止本项目推理服务'

dev:
	@set -eu; \
	if [ -f "$(ENV_FILE)" ]; then set -a; . "$(ENV_FILE)"; set +a; fi; \
	if [ -f "$(LOCAL_ENV_FILE)" ]; then set -a; . "$(LOCAL_ENV_FILE)"; set +a; fi; \
	if [ -z "$${INFERENCE_API_TOKEN:-}" ]; then \
	  printf '缺少 INFERENCE_API_TOKEN。请配置 %s，或通过环境变量传入。\n' "$(ENV_FILE)" >&2; exit 1; \
	fi; \
	if [ ! -x "$(PYTHON)" ]; then printf '找不到 Python: %s\n' "$(PYTHON)" >&2; exit 1; fi; \
	"$(PYTHON)" -c 'import torch, fastapi, uvicorn' || { printf 'Python 环境缺少推理服务依赖: %s\n' "$(PYTHON)" >&2; exit 1; }; \
	mkdir -p "$(RUNTIME_DIR)"; \
	if [ -f "$(PID_FILE)" ]; then \
	  pid=$$(<"$(PID_FILE)"); \
	  if kill -0 "$$pid" 2>/dev/null; then \
	    command_line=$$(ps -p "$$pid" -o command= 2>/dev/null || true); \
	    case "$$command_line" in *"$(PROJECT_DIR)/scripts/inference_server.py"*) printf '推理服务已运行，PID=%s\n' "$$pid"; exit 0 ;; esac; \
	  fi; \
	  rm -f "$(PID_FILE)"; \
	fi; \
	if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:$(PORT) -sTCP:LISTEN >/dev/null 2>&1; then \
	  printf '端口 %s 已被占用；为避免重复加载 GPU 模型，本次不启动。\n' "$(PORT)" >&2; exit 1; \
	fi; \
	cd "$(PROJECT_DIR)"; \
	nohup "$(PYTHON)" "$(PROJECT_DIR)/scripts/inference_server.py" --host "$(HOST)" --port "$(PORT)" \
	  >"$(LOG_FILE)" 2>&1 </dev/null & \
	pid=$$!; printf '%s\n' "$$pid" > "$(PID_FILE)"; \
	printf 'Python 推理服务已启动，PID=%s，日志：%s\n' "$$pid" "$(LOG_FILE)"; \
	printf '模型加载完成后运行 make status 查看 readiness。\n'

status:
	@if [ ! -f "$(PID_FILE)" ]; then printf '推理服务未由本项目 Makefile 启动。\n'; exit 1; fi
	@pid=$$(<"$(PID_FILE)"); \
	if ! kill -0 "$$pid" 2>/dev/null; then printf '记录的服务进程已退出，日志：%s\n' "$(LOG_FILE)"; exit 1; fi; \
	printf '推理服务进程运行中，PID=%s\n' "$$pid"; \
	curl -sS --max-time 5 -w '\nHTTP %{http_code}\n' "http://$(HOST):$(PORT)/readyz" || true

logs:
	@if [ ! -f "$(LOG_FILE)" ]; then printf '日志文件尚未生成：%s\n' "$(LOG_FILE)"; exit 1; fi
	@tail -f "$(LOG_FILE)"

stop:
	@if [ ! -f "$(PID_FILE)" ]; then printf '没有由本项目 Makefile 管理的推理服务进程。\n'; exit 0; fi
	@set -eu; \
	pid=$$(<"$(PID_FILE)"); \
	if ! kill -0 "$$pid" 2>/dev/null; then rm -f "$(PID_FILE)"; printf '已清理过期 PID 文件。\n'; exit 0; fi; \
	command_line=$$(ps -p "$$pid" -o command= 2>/dev/null || true); \
	case "$$command_line" in *"$(PROJECT_DIR)/scripts/inference_server.py"*) ;; *) printf 'PID=%s 不属于本项目推理服务，拒绝停止。\n' "$$pid" >&2; exit 1 ;; esac; \
	kill -TERM "$$pid"; \
	for ((attempt = 0; attempt < 30; attempt += 1)); do \
	  if ! kill -0 "$$pid" 2>/dev/null; then rm -f "$(PID_FILE)"; printf '推理服务已停止。\n'; exit 0; fi; \
	  sleep 1; \
	done; \
	printf '已发送停止信号，进程仍在退出；请查看日志：%s\n' "$(LOG_FILE)"; exit 1
