
from pydantic import BaseModel


class LLMRequest(BaseModel):
    prompt: str
    monologue: str
    phrase: str
    reponse: str


class LLMResponse(BaseModel):
    phrase: str
