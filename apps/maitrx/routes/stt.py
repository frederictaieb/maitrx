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

from apps.maitrx.config import WHISPER_MODEL_NAME
from apps.maitrx.runtime.whisper_runtime import WhisperRuntime
from apps.maitrx.services.stt import STTService
from apps.maitrx.schemas.stt import STTRequest, STTResponse
from apps.maitrx.managers.ai_manager import ai_manager

from apps.shared.logger import get_logger


logger = get_logger(__name__)


router = APIRouter(
    prefix="/api/stt",
    tags=["stt"],
)


runtime = WhisperRuntime(
    model_name=WHISPER_MODEL_NAME,
)


stt_service = STTService(
    runtime=runtime,
)


@router.post(
    "/transcribe",
    response_model=STTResponse,
)
@ai_manager.managed("stt")
def transcribe(
    request: STTRequest = Depends(
        STTRequest.as_form
    ),
    audio: UploadFile = File(...),
):

    try:

        with TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            suffix = (
                Path(audio.filename or "audio.wav").suffix
                or ".wav"
            )

            audio_path = (
                temp_dir / f"input{suffix}"
            )

            with audio_path.open("wb") as buffer:

                shutil.copyfileobj(
                    audio.file,
                    buffer,
                )

            if audio_path.stat().st_size == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Audio file is empty",
                )

            text = stt_service.transcribe(
                audio_path=audio_path,
                language=request.language,
                beam_size=request.beam_size,
                vad_filter=request.vad_filter,
            )

            return STTResponse(
                text=text,
            )

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(
            "Transcription failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Transcription failed",
        ) from exc

    finally:

        audio.file.close()