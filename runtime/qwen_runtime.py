import time
from pathlib import Path

import torch
from qwen_tts import Qwen3TTSModel

from apps.shared.logger import get_logger

logger = get_logger(__name__)


class QwenRuntime:

    def __init__(
        self,
        model_path: str | Path,
    ):
        self.model_path = Path(model_path)
        self.model: Qwen3TTSModel | None = None

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16

        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16

        else:
            self.device = "cpu"
            self.dtype = torch.float32

    def load(self) -> None:

        if self.model is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Qwen model not found: {self.model_path}"
            )

        logger.info(
            f"[QWEN] Loading model on device={self.device}, "
            f"dtype={self.dtype}"
        )

        kwargs = {
            "dtype": self.dtype,
            "local_files_only": True,
        }

        if self.device == "cuda":
            kwargs["device_map"] = "cuda:0"
            kwargs["attn_implementation"] = "sdpa"

        elif self.device == "mps":
            kwargs["device_map"] = "mps"

        else:
            kwargs["device_map"] = "cpu"

        start = time.time()

        self.model = Qwen3TTSModel.from_pretrained(
            str(self.model_path),
            **kwargs,
        )

        logger.info(
            f"[QWEN] Model loaded in "
            f"{time.time() - start:.2f}s"
        )

    def get_model(self) -> Qwen3TTSModel:

        if self.model is None:
            self.load()

        return self.model