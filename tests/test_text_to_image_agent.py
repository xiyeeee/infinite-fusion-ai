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
    def test_uses_only_image_generation_tool_and_returns_png_data_url(self):
        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), color=(25, 70, 90)).save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        captured = {}

        async def openai_response(request):
            captured["authorization"] = request.headers.get("authorization")
            captured["url"] = str(request.url)
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json={"output": [{
                "type": "image_generation_call",
                "result": image_base64,
                "revised_prompt": "A single, centered fantasy seed pod.",
            }]})

        async def generate():
            async with httpx.AsyncClient(transport=httpx.MockTransport(openai_response)) as client:
                settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"),
                                    openai_api_key="openai-test-key")
                agent = TextToImageAgent(settings, client)
                return await agent.generate("一枚发光的奇幻种子")

        result = asyncio.run(generate())

        self.assertEqual("Bearer openai-test-key", captured["authorization"])
        self.assertEqual("https://opencode.ai/inference/openai/v1/responses", captured["url"])
        self.assertIn("唯一职责", captured["payload"]["instructions"])
        self.assertEqual([{"type": "image_generation", "model": "gpt-image-2.5-sunburst",
                           "action": "generate", "size": "1024x1024", "quality": "medium",
                           "background": "opaque", "output_format": "png"}], captured["payload"]["tools"])
        self.assertEqual("image_generation", captured["payload"]["tool_choice"]["type"])
        self.assertEqual(f"data:image/png;base64,{image_base64}", result["imageDataUrl"])
        self.assertEqual("A single, centered fantasy seed pod.", result["revisedPrompt"])

    def test_requires_openai_key_only_when_image_generation_is_requested(self):
        settings = Settings(token="service-token", root=Path("/tmp/infinite-fusion-image-agent-test"))
        agent = TextToImageAgent(settings)

        with self.assertRaises(ServiceError) as error:
            asyncio.run(agent.generate("生成一枚星球罗盘"))

        self.assertEqual(503, error.exception.status)
        self.assertEqual("IMAGE_AGENT_NOT_CONFIGURED", error.exception.code)


if __name__ == "__main__":
    unittest.main()
