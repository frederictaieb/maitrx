import gc

import httpx
import torch

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from apps.maitrx.config import (
    OLLAMA_URL,
    OLLAMA_MODEL,
    QWEN_MODEL_PATH,
    WHISPER_MODEL_NAME,
    INSIGHTFACE_SWAPPER_MODEL_PATH,
)

from apps.maitrx.routes.tts import runtime as qwen_runtime
from apps.maitrx.routes.tts import voice_clone_service
from apps.maitrx.routes.stt import runtime as whisper_runtime
from apps.maitrx.routes.faceswap import runtime as insightface_runtime

from apps.shared.logger import get_logger


logger = get_logger(__name__)


class ModelManager:

    # ==================================================
    # STATUS
    # ==================================================

    async def get_ollama_status(self) -> dict:

        try:

            async with httpx.AsyncClient(
                timeout=5.0,
            ) as client:

                response = await client.get(
                    f"{OLLAMA_URL.rstrip('/')}/api/ps"
                )

                response.raise_for_status()

                models = response.json().get(
                    "models",
                    [],
                )

            model_name = OLLAMA_MODEL

            if ":" not in model_name:
                model_name += ":latest"

            current_model = next(
                (
                    model
                    for model in models
                    if model.get("name") == model_name
                    or model.get("model") == model_name
                ),
                None,
            )

            return {
                "model": OLLAMA_MODEL,
                "available": True,
                "loaded": current_model is not None,
                "size_bytes": (
                    current_model.get("size")
                    if current_model else None
                ),
                "size_vram_bytes": (
                    current_model.get("size_vram")
                    if current_model else None
                ),
            }

        except (
            httpx.HTTPError,
            ValueError,
        ):

            return {
                "model": OLLAMA_MODEL,
                "available": False,
                "loaded": None,
                "size_bytes": None,
                "size_vram_bytes": None,
            }

    def get_qwen_status(self) -> dict:

        return {
            "model": "Qwen3-TTS",
            "loaded": qwen_runtime.model is not None,
            "device": str(qwen_runtime.device),
            "model_path": str(QWEN_MODEL_PATH),
        }

    def get_whisper_status(self) -> dict:

        return {
            "model": WHISPER_MODEL_NAME,
            "loaded": whisper_runtime.model is not None,
            "device": whisper_runtime.device,
            "compute_type": whisper_runtime.compute_type,
        }

    def get_insightface_status(self) -> dict:

        return {
            "model": "buffalo_l + inswapper_128",
            "loaded": (
                insightface_runtime.app_face is not None
                and insightface_runtime.swapper is not None
            ),
            "providers": insightface_runtime.providers,
            "model_path": str(
                INSIGHTFACE_SWAPPER_MODEL_PATH
            ),
        }

    async def get_model_status(
        self,
        model_name: str,
    ) -> dict:

        if model_name == "llm":
            return await self.get_ollama_status()

        if model_name == "tts":
            return self.get_qwen_status()

        if model_name == "stt":
            return self.get_whisper_status()

        if model_name == "faceswap":
            return self.get_insightface_status()

        raise HTTPException(
            status_code=404,
            detail=f"Unknown model: {model_name}",
        )

    async def get_status(self) -> dict:

        return {
            "llm": await self.get_ollama_status(),
            "tts": self.get_qwen_status(),
            "stt": self.get_whisper_status(),
            "faceswap": self.get_insightface_status(),
        }

    # ==================================================
    # MEMORY CLEANUP
    # ==================================================

    @staticmethod
    def release_memory() -> None:

        gc.collect()

        if torch.cuda.is_initialized():

            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        if torch.backends.mps.is_available():

            torch.mps.synchronize()
            torch.mps.empty_cache()

    # ==================================================
    # OLLAMA
    # ==================================================

    async def set_ollama_keep_alive(
        self,
        keep_alive: int,
    ) -> None:

        try:

            async with httpx.AsyncClient(
                timeout=300.0,
            ) as client:

                response = await client.post(
                    f"{OLLAMA_URL.rstrip('/')}/api/generate",
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": "",
                        "stream": False,
                        "keep_alive": keep_alive,
                    },
                )

                response.raise_for_status()

        except httpx.HTTPError as exc:

            logger.exception(
                "Ollama model operation failed"
            )

            raise HTTPException(
                status_code=502,
                detail="Ollama model operation failed",
            ) from exc

    # ==================================================
    # LOCAL MODELS - LOAD
    # ==================================================

    def load_local_model(
        self,
        model_name: str,
    ) -> None:

        if model_name == "tts":

            qwen_runtime.load()

        elif model_name == "stt":

            whisper_runtime.load()

        elif model_name == "faceswap":

            insightface_runtime.ensure_loaded()

        else:

            raise HTTPException(
                status_code=404,
                detail=f"Unknown model: {model_name}",
            )

    # ==================================================
    # LOCAL MODELS - UNLOAD
    # ==================================================

    def unload_local_model(
        self,
        model_name: str,
    ) -> None:

        if model_name == "tts":

            # Libérer les prompts vocaux avant de décharger Qwen.
            voice_clone_service.clear_cache()
            qwen_runtime.model = None

        elif model_name == "stt":

            whisper_runtime.model = None

        elif model_name == "faceswap":

            insightface_runtime.app_face = None
            insightface_runtime.swapper = None

        else:

            raise HTTPException(
                status_code=404,
                detail=f"Unknown model: {model_name}",
            )

        self.release_memory()

    # ==================================================
    # LOAD
    # ==================================================

    async def load(
        self,
        model_name: str,
    ) -> dict:

        logger.info(
            "[MODELS] Loading %s",
            model_name,
        )

        if model_name == "llm":

            await self.set_ollama_keep_alive(
                keep_alive=-1,
            )

        else:

            await run_in_threadpool(
                self.load_local_model,
                model_name,
            )

        status = await self.get_model_status(
            model_name
        )

        logger.info(
            "[MODELS] Load completed: %s",
            model_name,
        )

        return status

    # ==================================================
    # UNLOAD
    # ==================================================

    async def unload(
        self,
        model_name: str,
    ) -> dict:

        logger.info(
            "[MODELS] Unloading %s",
            model_name,
        )

        if model_name == "llm":

            await self.set_ollama_keep_alive(
                keep_alive=0,
            )

        else:

            await run_in_threadpool(
                self.unload_local_model,
                model_name,
            )

        status = await self.get_model_status(
            model_name
        )

        logger.info(
            "[MODELS] Unload completed: %s",
            model_name,
        )

        return status


model_manager = ModelManager()
