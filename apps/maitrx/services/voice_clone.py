from pathlib import Path

from qwen_tts import VoiceClonePromptItem

from apps.maitrx.runtime.qwen_runtime import QwenRuntime


class VoiceCloneService:

    def __init__(
        self,
        runtime: QwenRuntime,
    ):
        self.runtime = runtime

    def create_prompt(
        self,
        ref_text: str,
        ref_audio_path: str | Path,
    ) -> list[VoiceClonePromptItem]:

        model = self.runtime.get_model()

        return model.create_voice_clone_prompt(
            ref_text=ref_text,
            ref_audio=str(ref_audio_path),
            x_vector_only_mode=False,
        )