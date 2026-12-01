# INFINITE FUSION MODIFICATION: Added isolated configuration for the text-to-image Agent.
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    token: str
    root: Path
    device: str = "mps"
    queue_capacity: int = 4
    subscriber_capacity: int = 64
    subscriber_limit: int = 32
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 16_000_000
    send_timeout: float = 10.0
    zhipu_api_key: str = ""
    zhipu_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    zhipu_image_model: str = "cogview-3-flash"
    zhipu_text_model: str = "glm-4-flash"
    zhipu_timeout_seconds: float = 180.0

    def __post_init__(self):
        if not self.token.strip():
            raise ValueError("INFERENCE_API_TOKEN must be configured")
        if min(self.queue_capacity, self.subscriber_capacity, self.subscriber_limit,
               self.max_upload_bytes, self.max_image_pixels, self.send_timeout,
               self.zhipu_timeout_seconds) <= 0:
            raise ValueError("Service capacity and limits must be positive")

    @classmethod
    def from_env(cls):
        return cls(
            token=os.environ.get("INFERENCE_API_TOKEN", ""),
            root=Path(os.environ.get("INFERENCE_STORAGE_ROOT", "~/.infinite-fusion/inference-tasks")).expanduser().resolve(),
            device=os.environ.get("INFERENCE_DEVICE", "mps"),
            queue_capacity=int(os.environ.get("INFERENCE_QUEUE_CAPACITY", "4")),
            subscriber_capacity=int(os.environ.get("INFERENCE_SUBSCRIBER_CAPACITY", "64")),
            subscriber_limit=int(os.environ.get("INFERENCE_SUBSCRIBER_LIMIT", "32")),
            zhipu_api_key=os.environ.get("ZHIPU_API_KEY", ""),
            zhipu_base_url=os.environ.get("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            zhipu_image_model=os.environ.get("ZHIPU_IMAGE_MODEL", "cogview-3-flash"),
            zhipu_text_model=os.environ.get("ZHIPU_TEXT_MODEL", "glm-4-flash"),
            zhipu_timeout_seconds=float(os.environ.get("ZHIPU_TIMEOUT_SECONDS", "180")),
        )
