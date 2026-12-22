from typing import Literal

from fastapi import APIRouter

from apps.maitrx.managers.ai_manager import ai_manager
from apps.maitrx.managers.model_manager import model_manager


router = APIRouter(
    prefix="/api/models",
    tags=["models"],
)


ModelName = Literal[
    "llm",
    "tts",
    "stt",
    "faceswap",
]


@router.post("/{model_name}/load")
async def load_model(
    model_name: ModelName,
):

    async with ai_manager.execute(
        f"load:{model_name}"
    ):

        return await model_manager.load(
            model_name
        )


@router.post("/{model_name}/unload")
async def unload_model(
    model_name: ModelName,
):

    async with ai_manager.execute(
        f"unload:{model_name}"
    ):

        return await model_manager.unload(
            model_name
        )