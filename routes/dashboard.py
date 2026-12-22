from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from apps.maitrx.managers.ai_manager import ai_manager
from apps.maitrx.managers.model_manager import model_manager
from apps.maitrx.managers.resource_manager import resource_manager
from apps.maitrx.managers.memory_manager import memory_manager

from apps.shared.logger import get_logger


logger = get_logger(__name__)


router = APIRouter(
    prefix="/dashboard",
    tags=["dashboard"],
    include_in_schema=False,
)


BASE_DIR = Path(__file__).resolve().parents[1]


templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates"),
)


ModelName = Literal[
    "llm",
    "tts",
    "stt",
    "faceswap",
]


async def get_dashboard_context() -> dict:

    return {
        "tasks": ai_manager.get_status(),
        "models": await model_manager.get_status(),
        "resources": await run_in_threadpool(
            resource_manager.get_status
        ),
        "memory": memory_manager.get_status(),
    }


@router.get("", response_class=HTMLResponse)
async def dashboard(request: Request):

    context = await get_dashboard_context()

    return templates.TemplateResponse(
        request=request,
        name="dashboard/index.html",
        context=context,
    )


@router.get("/status", response_class=HTMLResponse)
async def dashboard_status(request: Request):

    context = await get_dashboard_context()

    return templates.TemplateResponse(
        request=request,
        name="dashboard/status.html",
        context=context,
    )


@router.post(
    "/models/{model_name}/{action}",
    response_class=HTMLResponse,
)
async def model_action(
    model_name: ModelName,
    action: Literal["load", "unload"],
):

    try:

        async with ai_manager.execute(
            f"{action}:{model_name}"
        ):

            if action == "load":

                status = await model_manager.load(
                    model_name
                )

            else:

                status = await model_manager.unload(
                    model_name
                )

        expected = action == "load"

        if status.get("loaded") is expected:

            return HTMLResponse(
                f"{model_name.upper()} : {action} completed."
            )

        return HTMLResponse(
            "Unable to confirm model state."
        )

    except HTTPException as exc:

        logger.warning(
            "Dashboard model action failed: %s",
            exc.detail,
        )

        return HTMLResponse(
            f"Operation refused (HTTP {exc.status_code})."
        )

    except Exception:

        logger.exception(
            "Dashboard model action failed"
        )

        return HTMLResponse(
            "Model operation failed. Check server logs."
        )