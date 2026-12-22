import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException,
)

from fastapi.responses import Response

from apps.maitrx.config import QWEN_MODEL_PATH
from apps.maitrx.runtime.qwen_runtime import QwenRuntime
from apps.maitrx.models.tts_options import TTSOptions
from apps.maitrx.services.tts import TTSService
from apps.maitrx.services.voice_clone import VoiceCloneService
from apps.maitrx.schemas.tts import TTSRequest
from apps.maitrx.managers.ai_manager import ai_manager

from apps.shared.logger import get_logger


logger = get_logger(__name__)


router = APIRouter(
    prefix="/api/tts",
    tags=["tts"],
)


runtime = QwenRuntime(
    model_path=QWEN_MODEL_PATH,
)


tts_service = TTSService(
    runtime=runtime,
)


voice_clone_service = VoiceCloneService(
    runtime=runtime,
)


@router.post(
    "/voice-clone",
    responses={
        200: {
            "content": {
                "audio/wav": {}
            },
            "description": "Generated audio",
        }
    },
)
@ai_manager.managed("tts")
def voice_clone(
    request: TTSRequest = Depends(TTSRequest.as_form),
    ref_audio: UploadFile = File(...),
):

    try:

        with TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            suffix = (
                Path(ref_audio.filename or "").suffix
                or ".wav"
            )

            ref_audio_path = (
                temp_dir / f"reference{suffix}"
            )

            output_path = (
                temp_dir / "generated.wav"
            )

            with ref_audio_path.open("wb") as buffer:

                shutil.copyfileobj(
                    ref_audio.file,
                    buffer,
                )

            if ref_audio_path.stat().st_size == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Reference audio is empty.",
                )

            options = TTSOptions(
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )

            voice_clone_prompt = (
                voice_clone_service.create_prompt(
                    ref_text=request.ref_text,
                    ref_audio_path=ref_audio_path,
                )
            )

            tts_service.generate_voice_clone(
                text=request.text,
                voice_clone_prompt=voice_clone_prompt,
                output_path=output_path,
                language=request.language,
                options=options,
            )

            return Response(
                content=output_path.read_bytes(),
                media_type="audio/wav",
                headers={
                    "Content-Disposition": (
                        'attachment; filename="generated.wav"'
                    ),
                },
            )

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(
            "Voice cloning failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Voice cloning failed.",
        ) from exc

    finally:

        ref_audio.file.close()