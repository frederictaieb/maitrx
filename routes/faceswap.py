import shutil

from pathlib import Path
from tempfile import mkdtemp

from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException,
)

from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from apps.maitrx.config import (
    INSIGHTFACE_SWAPPER_MODEL_PATH,
)

from apps.maitrx.runtime.insightface_runtime import (
    InsightFaceRuntime,
)

from apps.maitrx.services.faceswap import (
    FaceSwapService,
)

from apps.maitrx.schemas.faceswap import (
    FaceSwapRequest,
)

from apps.maitrx.managers.ai_manager import (
    ai_manager,
)

from apps.shared.logger import get_logger


logger = get_logger(__name__)


router = APIRouter(
    prefix="/api/faceswap",
    tags=["faceswap"],
)


runtime = InsightFaceRuntime(
    model_path=INSIGHTFACE_SWAPPER_MODEL_PATH,
)


@router.post(
    "/video",
    response_class=FileResponse,
    responses={
        200: {
            "content": {
                "video/mp4": {}
            },
            "description": "Generated video",
        }
    },
)
@ai_manager.managed("faceswap")
def faceswap_video(
    request: FaceSwapRequest = Depends(
        FaceSwapRequest.as_form
    ),
    source_image: UploadFile = File(...),
    target_video: UploadFile = File(...),
):

    temp_dir = Path(
        mkdtemp(prefix="maitrx_faceswap_")
    )

    try:

        image_suffix = (
            Path(source_image.filename or "").suffix
            or ".jpg"
        )

        video_suffix = (
            Path(target_video.filename or "").suffix
            or ".mp4"
        )

        source_image_path = (
            temp_dir / f"source{image_suffix}"
        )

        target_clip_path = (
            temp_dir / f"target{video_suffix}"
        )

        output_path = (
            temp_dir / "faceswap.mp4"
        )

        with source_image_path.open("wb") as buffer:

            shutil.copyfileobj(
                source_image.file,
                buffer,
            )

        with target_clip_path.open("wb") as buffer:

            shutil.copyfileobj(
                target_video.file,
                buffer,
            )

        if (
            source_image_path.stat().st_size == 0
            or target_clip_path.stat().st_size == 0
        ):

            raise HTTPException(
                status_code=400,
                detail="Empty input file.",
            )

        FaceSwapService.swap_image_on_clip(
            runtime=runtime,
            source_image_path=source_image_path,
            target_clip_path=target_clip_path,
            output_path=output_path,
            face_index=request.face_index,
        )

        return FileResponse(
            path=str(output_path),
            media_type="video/mp4",
            filename="faceswap.mp4",
            background=BackgroundTask(
                shutil.rmtree,
                temp_dir,
                ignore_errors=True,
            ),
        )

    except HTTPException:

        shutil.rmtree(
            temp_dir,
            ignore_errors=True,
        )

        raise

    except Exception as exc:

        shutil.rmtree(
            temp_dir,
            ignore_errors=True,
        )

        logger.exception(
            "FaceSwap failed"
        )

        raise HTTPException(
            status_code=500,
            detail="FaceSwap failed.",
        ) from exc

    finally:

        source_image.file.close()
        target_video.file.close()