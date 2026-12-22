from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from apps.maitrx.config import (
    MEMORY_MANAGEMENT_ENABLED,
    MEMORY_STRICT_MODE,
    MIN_FREE_RAM_MB,
    MIN_FREE_VRAM_MB,
    MODEL_MEMORY_REQUIREMENTS_MB,
    MODEL_WORKING_MEMORY_MB,
)

from apps.maitrx.managers.model_manager import model_manager
from apps.maitrx.managers.resource_manager import resource_manager

from apps.shared.logger import get_logger


logger = get_logger(__name__)


class MemoryManager:

    def __init__(self):

        self.last_decision = None

    # ==================================================
    # STATUS
    # ==================================================

    def get_status(self) -> dict:

        return {
            "enabled": MEMORY_MANAGEMENT_ENABLED,
            "strict_mode": MEMORY_STRICT_MODE,
            "min_free_ram_mb": MIN_FREE_RAM_MB,
            "min_free_vram_mb": MIN_FREE_VRAM_MB,
            "model_requirements_mb": (
                MODEL_MEMORY_REQUIREMENTS_MB
            ),
            "model_working_memory_mb": (
                MODEL_WORKING_MEMORY_MB
            ),
            "last_decision": self.last_decision,
        }

    # ==================================================
    # MEMORY CHECK
    # ==================================================

    @staticmethod
    def get_memory_requirement(
        model_name: str,
        loaded: bool,
    ) -> int:

        if loaded:

            return MODEL_WORKING_MEMORY_MB[
                model_name
            ]

        return MODEL_MEMORY_REQUIREMENTS_MB[
            model_name
        ]

    @staticmethod
    def uses_cuda(
        model_name: str,
        model_status: dict,
    ) -> bool:

        if model_name == "llm":
            return True

        if model_name == "faceswap":

            providers = model_status.get(
                "providers",
                [],
            )

            return (
                "CUDAExecutionProvider" in providers
                or "TensorrtExecutionProvider" in providers
            )

        device = str(
            model_status.get("device", "")
        )

        return device.startswith("cuda")

    async def check_memory(
        self,
        model_name: str,
        model_status: dict,
    ) -> dict:

        resources = await run_in_threadpool(
            resource_manager.get_status
        )

        required_mb = self.get_memory_requirement(
            model_name=model_name,
            loaded=model_status.get("loaded") is True,
        )

        ram = resources["ram"]
        gpu = resources["gpu"]

        backend = gpu.get("backend")

        available_ram_mb = ram["available_mb"]

        available_vram_mb = None
        required_vram_mb = None

        # ==============================================
        # NVIDIA CUDA
        # ==============================================

        if (
            backend == "cuda"
            and self.uses_cuda(
                model_name,
                model_status,
            )
        ):

            device = gpu["devices"][0]

            available_vram_mb = device["free_mb"]

            required_ram_mb = MIN_FREE_RAM_MB

            required_vram_mb = (
                required_mb
                + MIN_FREE_VRAM_MB
            )

        # ==============================================
        # APPLE SILICON / CPU
        # ==============================================

        else:

            required_ram_mb = (
                required_mb
                + MIN_FREE_RAM_MB
            )

        ram_ok = (
            available_ram_mb >= required_ram_mb
        )

        vram_ok = (
            required_vram_mb is None
            or available_vram_mb >= required_vram_mb
        )

        return {
            "model": model_name,
            "backend": backend,
            "already_loaded": (
                model_status.get("loaded") is True
            ),
            "available_ram_mb": available_ram_mb,
            "required_ram_mb": required_ram_mb,
            "available_vram_mb": available_vram_mb,
            "required_vram_mb": required_vram_mb,
            "ram_ok": ram_ok,
            "vram_ok": vram_ok,
            "sufficient": ram_ok and vram_ok,
        }

    # ==================================================
    # LRU - LEAST RECENTLY USED
    # ==================================================

    @staticmethod
    def get_unload_candidates(
        requested_model: str,
        models_status: dict,
        last_used: dict,
    ) -> list[str]:

        candidates = [
            model_name
            for model_name, status
            in models_status.items()
            if (
                model_name != requested_model
                and status.get("loaded") is True
            )
        ]

        candidates.sort(
            key=lambda model_name: last_used.get(
                model_name,
                0,
            )
        )

        return candidates

    # ==================================================
    # PREPARE MODEL
    # ==================================================

    async def prepare(
        self,
        model_name: str,
        last_used: dict,
    ) -> None:

        if not MEMORY_MANAGEMENT_ENABLED:
            return

        if model_name not in MODEL_MEMORY_REQUIREMENTS_MB:
            return

        model_status = await model_manager.get_model_status(
            model_name
        )

        memory = await self.check_memory(
            model_name,
            model_status,
        )

        unloaded_models = []

        # ==============================================
        # MEMORY ALREADY SUFFICIENT
        # ==============================================

        if memory["sufficient"]:

            self.last_decision = {
                "action": "none",
                "requested_model": model_name,
                "unloaded_models": [],
                "memory": memory,
            }

            return

        logger.warning(
            "[MEMORY] Insufficient memory for %s",
            model_name,
        )

        # ==============================================
        # FIND UNLOAD CANDIDATES
        # ==============================================

        models_status = await model_manager.get_status()

        candidates = self.get_unload_candidates(
            requested_model=model_name,
            models_status=models_status,
            last_used=last_used,
        )

        # ==============================================
        # UNLOAD MODELS ONE AT A TIME
        # ==============================================

        for candidate in candidates:

            logger.info(
                "[MEMORY] Unloading %s to prepare %s",
                candidate,
                model_name,
            )

            try:

                status = await model_manager.unload(
                    candidate
                )

            except Exception:

                logger.exception(
                    "[MEMORY] Unable to unload %s",
                    candidate,
                )

                continue

            if status.get("loaded") is False:

                unloaded_models.append(candidate)

                last_used.pop(
                    candidate,
                    None,
                )

            memory = await self.check_memory(
                model_name,
                model_status,
            )

            if memory["sufficient"]:

                self.last_decision = {
                    "action": "unload",
                    "requested_model": model_name,
                    "unloaded_models": unloaded_models,
                    "memory": memory,
                }

                logger.info(
                    "[MEMORY] Enough memory available for %s",
                    model_name,
                )

                return

        # ==============================================
        # MEMORY STILL INSUFFICIENT
        # ==============================================

        self.last_decision = {
            "action": (
                "rejected"
                if MEMORY_STRICT_MODE
                else "warning"
            ),
            "requested_model": model_name,
            "unloaded_models": unloaded_models,
            "memory": memory,
        }

        logger.warning(
            "[MEMORY] Still insufficient memory for %s",
            model_name,
        )

        if MEMORY_STRICT_MODE:

            raise HTTPException(
                status_code=503,
                detail={
                    "message": "Insufficient memory",
                    "model": model_name,
                    "unloaded_models": unloaded_models,
                    "memory": memory,
                },
            )


memory_manager = MemoryManager()