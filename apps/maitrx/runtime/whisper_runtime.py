import time

import torch
from faster_whisper import WhisperModel

from apps.maitrx.config import WHISPER_MODELS_DIR
from apps.shared.logger import get_logger


logger = get_logger(__name__)


class WhisperRuntime:

    def __init__(
        self,
        model_name: str = "small",
    ):
        self.model_name = model_name
        self.model: WhisperModel | None = None

        if torch.cuda.is_available():
            self.device = "cuda"
            self.compute_type = "float16"

        else:
            self.device = "cpu"
            self.compute_type = "int8"

    def load(self) -> None:

        if self.model is not None:
            return

        WHISPER_MODELS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "[WHISPER] Loading model=%s device=%s compute_type=%s",
            self.model_name,
            self.device,
            self.compute_type,
        )

        start = time.time()

        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(WHISPER_MODELS_DIR),
        )

        logger.info(
            "[WHISPER] Model loaded in %.2fs",
            time.time() - start,
        )

    def get_model(self) -> WhisperModel:

        if self.model is None:
            self.load()

        return self.model