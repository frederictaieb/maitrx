from fastapi import Form

from pydantic import BaseModel, Field


class FaceSwapRequest(BaseModel):

    face_index: int = Field(
        default=0,
        ge=0,
    )

    @classmethod
    def as_form(
        cls,
        face_index: int = Form(0, ge=0),
    ):

        return cls(
            face_index=face_index,
        )