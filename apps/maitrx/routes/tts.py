import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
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
    ref_audio: UploadFile | None = File(None),
    ref_audio_sha256: str | None = Form(
        None,
        min_length=64,
        max_length=64,
        pattern=r"^[a-f0-9]{64}$",
    ),
):

    try:

        with TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            output_path = temp_dir / "generated.wav"

            if ref_audio is None:

                # Requête légère : réutiliser un prompt déjà présent.
                if ref_audio_sha256 is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Reference audio or SHA-256 is required.",
                    )

                voice_clone_prompt = voice_clone_service.get_cached_prompt(
                    ref_text=request.ref_text,
                    audio_hash=ref_audio_sha256,
                )

                if voice_clone_prompt is None:
                    # Le CORE renverra la requête avec le fichier audio.
                    logger.info("VOICE_REFERENCE_REQUIRED")

                    raise HTTPException(
                        status_code=409,
                        detail="VOICE_REFERENCE_REQUIRED",
                    )

            else:

                # Requête avec WAV : traitement habituel.
                suffix = (
                    Path(ref_audio.filename or "").suffix
                    or ".wav"
                )

                ref_audio_path = temp_dir / f"reference{suffix}"

                with ref_audio_path.open("wb") as buffer:
                    shutil.copyfileobj(ref_audio.file, buffer)

                if ref_audio_path.stat().st_size == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="Reference audio is empty.",
                    )

                voice_clone_prompt = voice_clone_service.create_prompt(
                    ref_text=request.ref_text,
                    ref_audio_path=ref_audio_path,
                )

            options = TTSOptions(
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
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

        if ref_audio is not None:
            ref_audio.file.close()
