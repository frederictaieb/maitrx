from fastapi import APIRouter

from apps.maitrx.schemas.llm import LLMRequest, LLMResponse
from apps.maitrx.services.llm import generate_phrase
from apps.maitrx.managers.ai_manager import ai_manager


router = APIRouter(
    prefix="/llm",
    tags=["LLM"],
)


@router.post(
    "",
    response_model=LLMResponse,
)
@ai_manager.managed("llm")
async def llm(req: LLMRequest):

    phrase = await generate_phrase(req)

    return LLMResponse(
        phrase=phrase,
    )