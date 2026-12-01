import asyncio
import base64
import json
from io import BytesIO
from pathlib import Path
import unittest

import httpx
from PIL import Image

from inference_service.config import Settings
from inference_service.store import ServiceError
from inference_service.text_to_image_agent import TextToImageAgent, TEXT_TO_IMAGE_SYSTEM_PROMPT


class TextToImageAgentTests(unittest.TestCase):
    def test_uses_cogview_and_returns_png_data_url(self):
        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), color=(25, 70, 90)).save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        captured = {}

        async def zhipu_response(request):
            if request.method == "POST":
                captured["authorization"] = request.headers.get("authorization")
                captured["url"] = str(request.url)
                captured["payload"] = json.loads(request.content)
                return httpx.Response(200, json={"data": [{"url": "https://images.example.test/cogview.png"}]})
            return httpx.Response(200, content=image_bytes, headers={"Content-Type": "image/png"})

        async def generate():
            async with httpx.AsyncClient(transport=httpx.MockTransport(zhipu_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"),
                                    zhipu_api_key="zhipu-test-key")
                agent = TextToImageAgent(settings, client)
                return await agent.generate("一枚发光的奇幻种子")

        result = asyncio.run(generate())

        self.assertEqual("Bearer zhipu-test-key", captured["authorization"])
        self.assertEqual("https://open.bigmodel.cn/api/paas/v4/images/generations", captured["url"])
        self.assertEqual("cogview-3-flash", captured["payload"]["model"])
        self.assertEqual("1024x1024", captured["payload"]["size"])
        self.assertIn("唯一职责", captured["payload"]["prompt"])
        self.assertIn("一枚发光的奇幻种子", captured["payload"]["prompt"])
        self.assertEqual(f"data:image/png;base64,{image_base64}", result["imageDataUrl"])
        self.assertEqual("一枚发光的奇幻种子", result["revisedPrompt"])

    def test_requires_zhipu_key_only_when_image_generation_is_requested(self):
        settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"))
        agent = TextToImageAgent(settings)

        with self.assertRaises(ServiceError) as error:
            asyncio.run(agent.generate("生成一枚星球罗盘"))

        self.assertEqual(503, error.exception.status)
        self.assertEqual("IMAGE_AGENT_NOT_CONFIGURED", error.exception.code)

    def test_maps_provider_rate_limit(self):
        async def provider_rate_limited(request):
            return httpx.Response(429, json={"error": {"message": "private provider detail"}})

        async def generate():
            async with httpx.AsyncClient(transport=httpx.MockTransport(provider_rate_limited)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"),
                                    zhipu_api_key="zhipu-test-key")
                agent = TextToImageAgent(settings, client)
                return await agent.generate("一枚发光的奇幻种子")

        with self.assertRaises(ServiceError) as error:
            asyncio.run(generate())

        self.assertEqual(429, error.exception.status)
        self.assertEqual("IMAGE_AGENT_RATE_LIMITED", error.exception.code)
        self.assertNotIn("private provider detail", error.exception.message)

    def test_detects_jpeg_from_bytes_instead_of_trusting_png_url_suffix(self):
        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), color=(25, 70, 90)).save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()

        async def zhipu_response(request):
            if request.method == "POST":
                return httpx.Response(200, json={"data": [{"url": "https://images.example.test/result.png"}]})
            return httpx.Response(200, content=image_bytes, headers={"Content-Type": "image/png"})

        async def generate():
            async with httpx.AsyncClient(transport=httpx.MockTransport(zhipu_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"),
                                    zhipu_api_key="zhipu-test-key")
                return await TextToImageAgent(settings, client).generate("测试 JPEG 输出")

        result = asyncio.run(generate())

        self.assertTrue(result["imageDataUrl"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
