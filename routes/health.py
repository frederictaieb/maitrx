from fastapi import APIRouter

from apps.maitrx.managers.ai_manager import ai_manager
from apps.maitrx.managers.model_manager import model_manager
from apps.maitrx.managers.resource_manager import resource_manager
from apps.maitrx.managers.memory_manager import memory_manager


router = APIRouter(
    prefix="/api/health",
    tags=["health"],
)


@router.get("")
async def health():

    return {
        "status": "ok",
        "service": "maitrx",
    }


@router.get("/tasks")
async def tasks():

    return ai_manager.get_status()


@router.get("/models")
async def models():

    return await model_manager.get_status()


@router.get("/gpu")
def gpu():

    return resource_manager.get_status()


@router.get("/memory")
async def memory():

    return memory_manager.get_status()