from fastapi import Form
from pydantic import BaseModel, Field


class STTRequest(BaseModel):

    language: str = "fr"
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True

    @classmethod
    def as_form(
        cls,
        language: str = Form("fr"),
        beam_size: int = Form(5, ge=1, le=10),
        vad_filter: bool = Form(True),
    ):

        return cls(
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )


class STTResponse(BaseModel):

    text: str