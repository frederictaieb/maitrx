from dataclasses import dataclass


@dataclass
class TTSOptions:

    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50

    def to_kwargs(self) -> dict:

        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }