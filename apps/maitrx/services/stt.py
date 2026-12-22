from pathlib import Path

from fastapi import HTTPException

from apps.maitrx.runtime.whisper_runtime import WhisperRuntime


class STTService:

    def __init__(
        self,
        runtime: WhisperRuntime,
    ):
        self.runtime = runtime

    def transcribe(
        self,
        audio_path: str | Path,
        language: str = "fr",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> str:

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Audio file not found: {audio_path}",
            )

        model = self.runtime.get_model()

        segments, _ = model.transcribe(
            str(audio_path),
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )

        return " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text and segment.text.strip()
        )