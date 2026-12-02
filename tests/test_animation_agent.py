import asyncio
import json
from pathlib import Path
import unittest

import httpx

from inference_service.animation_agent import AnimationAgent, EFFECT_IDS
from inference_service.config import Settings
from inference_service.store import ServiceError


class AnimationAgentTests(unittest.TestCase):
    def test_catalog_has_66_unique_effects(self):
        self.assertEqual(66, len(EFFECT_IDS))
        self.assertEqual(len(EFFECT_IDS), len(set(EFFECT_IDS)))

    def test_calls_chat_completion_and_returns_valid_plan(self):
        captured = {}

        async def model_response(request):
            captured["authorization"] = request.headers.get("authorization")
            captured["url"] = str(request.url)
            captured["session"] = request.headers.get("x-opencode-session")
            captured["payload"] = json.loads(request.content)
            content = json.dumps({
                "preset": "organic_float",
                "effects": [
                    {"id": "float", "intensity": 0.5, "speed": 0.8},
                    {"id": "noise_warp", "intensity": 0.4, "speed": 1.2},
                    {"id": "shadow_tendrils", "intensity": 0.7, "speed": 0.6},
                ],
            })
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async def plan():
            async with httpx.AsyncClient(transport=httpx.MockTransport(model_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-animation-test"),
                                    openai_api_key="opencode-test-key")
                return await AnimationAgent(settings, client).plan("一株会低语的黑色古树")

        result = asyncio.run(plan())

        self.assertEqual("Bearer opencode-test-key", captured["authorization"])
        self.assertTrue(captured["session"].startswith("ses_infinite_fusion_anim_"))
        self.assertEqual("https://opencode.ai/inference/go/openai/v1/chat/completions", captured["url"])
        self.assertEqual("deepseek-v4.1-flash", captured["payload"]["model"])
        self.assertIn("一株会低语的黑色古树", captured["payload"]["messages"][1]["content"])
        self.assertEqual("organic_float", result["preset"])
        self.assertEqual(3, len(result["effects"]))
        self.assertEqual("float", result["effects"][0]["id"])

    def test_invalid_effects_are_dropped_and_fallback_used(self):
        content = json.dumps({"preset": "bad", "effects": [
            {"id": "not_real", "intensity": 2, "speed": 0},
            {"id": "spin", "intensity": 99, "speed": -1},
        ]})

        async def model_response(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async def plan():
            async with httpx.AsyncClient(transport=httpx.MockTransport(model_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-animation-test"),
                                    openai_api_key="opencode-test-key")
                return await AnimationAgent(settings, client).plan("一枚漂浮的罗盘")

        result = asyncio.run(plan())

        self.assertEqual(1, len(result["effects"]))
        self.assertEqual("spin", result["effects"][0]["id"])
        self.assertEqual(1.0, result["effects"][0]["intensity"])
        self.assertEqual(0.3, result["effects"][0]["speed"])

    def test_falls_back_when_model_returns_garbage(self):
        async def model_response(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "我不知道该怎么动"}}]})

        async def plan():
            async with httpx.AsyncClient(transport=httpx.MockTransport(model_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-animation-test"),
                                    openai_api_key="opencode-test-key")
                return await AnimationAgent(settings, client).plan("一个不明物体")

        result = asyncio.run(plan())

        self.assertEqual(["float", "glow_pulse"], [effect["id"] for effect in result["effects"]])

    def test_requires_openai_key(self):
        settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-animation-test"))

        with self.assertRaises(ServiceError) as error:
            asyncio.run(AnimationAgent(settings).plan("一个物体"))

        self.assertEqual(503, error.exception.status)
        self.assertEqual("ANIMATION_AGENT_NOT_CONFIGURED", error.exception.code)


if __name__ == "__main__":
    unittest.main()
