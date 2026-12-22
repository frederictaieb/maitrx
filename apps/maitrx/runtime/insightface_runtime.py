from pathlib import Path

import insightface
import onnxruntime as ort

from fastapi import HTTPException
from insightface.app import FaceAnalysis

from apps.maitrx.config import INSIGHTFACE_MODELS_DIR
from apps.shared.logger import get_logger


logger = get_logger(__name__)


def choose_ort_providers() -> list[str]:

    available = ort.get_available_providers()

    gpu_priority = [
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CoreMLExecutionProvider",
    ]

    chosen = [
        provider
        for provider in gpu_priority
        if provider in available
    ]

    if "CPUExecutionProvider" in available:
        chosen.append("CPUExecutionProvider")

    return chosen or ["CPUExecutionProvider"]


def choose_ctx_id(providers: list[str]) -> int:

    if providers[0] == "CPUExecutionProvider":
        return -1

    return 0


class InsightFaceRuntime:

    def __init__(
        self,
        model_path: str | Path,
        ctx_id: int | None = None,
        det_size: tuple[int, int] = (640, 640),
        providers: list[str] | None = None,
    ):

        self.model_path = Path(model_path)
        self.det_size = det_size

        self.providers = (
            providers or choose_ort_providers()
        )

        self.ctx_id = (
            ctx_id
            if ctx_id is not None
            else choose_ctx_id(self.providers)
        )

        self.app_face = None
        self.swapper = None

    def load(self) -> None:

        if (
            self.app_face is not None
            and self.swapper is not None
        ):
            return

        if not self.model_path.is_file():

            raise HTTPException(
                status_code=500,
                detail="InsightFace swapper model not found",
            )

        INSIGHTFACE_MODELS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "[INSIGHTFACE] Loading providers=%s",
            self.providers,
        )

        self.app_face = FaceAnalysis(
            name="buffalo_l",
            root=str(INSIGHTFACE_MODELS_DIR),
            providers=self.providers,
        )

        self.app_face.prepare(
            ctx_id=self.ctx_id,
            det_size=self.det_size,
        )

        self.swapper = insightface.model_zoo.get_model(
            str(self.model_path),
            providers=self.providers,
        )

        if self.swapper is None:
            raise RuntimeError(
                "Unable to load InsightFace swapper"
            )

        logger.info(
            "[INSIGHTFACE] Models loaded"
        )

    def ensure_loaded(self) -> None:

        if (
            self.app_face is None
            or self.swapper is None
        ):
            self.load()