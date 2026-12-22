from fastapi import Form
from pydantic import BaseModel, Field


class TTSRequest(BaseModel):

    text: str = Field(min_length=1)
    ref_text: str = Field(min_length=1)

    language: str = "French"

    temperature: float = Field(default=0.8, gt=0)
    top_p: float = Field(default=0.9, gt=0, le=1)
    top_k: int = Field(default=50, ge=1)

    @classmethod
    def as_form(
        cls,
        text: str = Form(..., min_length=1),
        ref_text: str = Form(..., min_length=1),
        language: str = Form("French"),
        temperature: float = Form(0.8, gt=0),
        top_p: float = Form(0.9, gt=0, le=1),
        top_k: int = Form(50, ge=1),
    ):

        return cls(
            text=text,
            ref_text=ref_text,
            language=language,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )