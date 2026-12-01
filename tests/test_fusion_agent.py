import asyncio
import json
from pathlib import Path
import unittest

import httpx

from inference_service.config import Settings
from inference_service.fusion_agent import FusionPromptAgent
from inference_service.store import ServiceError


class FusionPromptAgentTests(unittest.TestCase):
    def test_calls_chat_completion_and_returns_fused_prompt(self):
        captured = {}

        async def zhipu_response(request):
            captured["authorization"] = request.headers.get("authorization")
            captured["url"] = str(request.url)
            captured["payload"] = json.loads(request.content)
            captured["session"] = request.headers.get("x-opencode-session")
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "一盏由星辉与古木交融而成的浮空罗盘，木纹中流转着湛蓝星光。"}}],
            })

        async def fuse():
            async with httpx.AsyncClient(transport=httpx.MockTransport(zhipu_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-fusion-agent-test"),
                                    openai_api_key="opencode-test-key")
                return await FusionPromptAgent(settings, client).fuse(["一枚星河罗盘", "一株发光的古木"])

        result = asyncio.run(fuse())

        self.assertEqual("Bearer opencode-test-key", captured["authorization"])
        self.assertTrue(captured["session"].startswith("ses_infinite_fusion_"))
        self.assertEqual("https://opencode.ai/inference/go/openai/v1/chat/completions", captured["url"])
        self.assertEqual("deepseek-v4.1-flash", captured["payload"]["model"])
        self.assertIn("星河罗盘", captured["payload"]["messages"][1]["content"])
        self.assertIn("发光的古木", captured["payload"]["messages"][1]["content"])
        self.assertIn("星辉与古木", result["prompt"])
        self.assertEqual("deepseek-v4.1-flash", result["agentModel"])

    def test_requires_openai_key(self):
        settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-fusion-agent-test"))

        with self.assertRaises(ServiceError) as error:
            asyncio.run(FusionPromptAgent(settings).fuse(["物品甲", "物品乙"]))

        self.assertEqual(503, error.exception.status)
        self.assertEqual("FUSION_AGENT_NOT_CONFIGURED", error.exception.code)

    def test_maps_provider_rate_limit_without_leaking_detail(self):
        async def provider_rate_limited(request):
            return httpx.Response(429, json={"error": {"message": "private provider detail"}})

        async def fuse():
            async with httpx.AsyncClient(transport=httpx.MockTransport(provider_rate_limited)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-fusion-agent-test"),
                                    openai_api_key="opencode-test-key")
                return await FusionPromptAgent(settings, client).fuse(["物品甲", "物品乙"])

        with self.assertRaises(ServiceError) as error:
            asyncio.run(fuse())

        self.assertEqual(429, error.exception.status)
        self.assertEqual("FUSION_AGENT_RATE_LIMITED", error.exception.code)
        self.assertNotIn("private provider detail", error.exception.message)

    def test_keeps_only_final_description_when_model_outputs_analysis(self):
        content = (
            "外形轮廓：长剑的剑身，罗盘的圆形主体\n"
            "关键材质：金属与木质\n\n"
            "融合后的物品描述：\n名为「星辉剑罗盘」的器物，以长剑为主体融入罗盘的圆形结构。"
        )

        async def zhipu_response(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async def fuse():
            async with httpx.AsyncClient(transport=httpx.MockTransport(zhipu_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-fusion-agent-test"),
                                    openai_api_key="opencode-test-key")
                return await FusionPromptAgent(settings, client).fuse(["长剑", "罗盘"])

        result = asyncio.run(fuse())

        self.assertEqual("名为「星辉剑罗盘」的器物，以长剑为主体融入罗盘的圆形结构。", result["prompt"])

    def test_rejects_non_ascii_empty_items(self):
        settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-fusion-agent-test"),
                            openai_api_key="opencode-test-key")

        with self.assertRaises(ServiceError) as error:
            asyncio.run(FusionPromptAgent(settings).fuse(["   ", "物品乙"]))

        self.assertEqual(422, error.exception.status)
        self.assertEqual("FUSION_ITEMS_INVALID", error.exception.code)


if __name__ == "__main__":
    unittest.main()
