import time
import gc

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen_tts import VoiceClonePromptItem

from apps.maitrx.models.tts_options import TTSOptions
from apps.maitrx.runtime.qwen_runtime import QwenRuntime
from apps.maitrx.helpers.chunking import ChunkingService

from apps.shared.logger import get_logger

logger = get_logger(__name__)


class TTSService:

    def __init__(
        self,
        runtime: QwenRuntime,
    ):
        self.runtime = runtime

    def generate_voice_clone(
        self,
        text: str,
        voice_clone_prompt: list[VoiceClonePromptItem],
        output_path: str | Path,
        language: str = "French",
        options: TTSOptions | None = None,
    ) -> Path:

        if options is None:
            options = TTSOptions()

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        chunks = ChunkingService.split_text(
            text=text,
            max_chars=800,
        )

        if not chunks:
            raise RuntimeError(
                "No text chunk to generate."
            )

        model = self.runtime.get_model()

        generated_wavs = []
        expected_sample_rate = None

        for index, chunk in enumerate(
            chunks,
            start=1,
        ):

            logger.info(
                "Generating chunk %s/%s",
                index,
                len(chunks),
            )

            start = time.perf_counter()

            wavs, sample_rate = model.generate_voice_clone(
                text=chunk,
                language=language,
                voice_clone_prompt=voice_clone_prompt,
                **options.to_kwargs(),
            )

            if not len(wavs):
                raise RuntimeError(
                    f"No audio for chunk {index}"
                )

            if expected_sample_rate is None:
                expected_sample_rate = sample_rate

            if sample_rate != expected_sample_rate:
                raise RuntimeError(
                    "Inconsistent sample rate"
                )

            wav = self.normalize_wav(wavs[0])

            generated_wavs.append(wav)

            del wavs

            gc.collect()

            if self.runtime.device == "cuda":
                torch.cuda.empty_cache()

            elif self.runtime.device == "mps":
                torch.mps.empty_cache()

            logger.info(
                "Chunk generated in %.2f seconds",
                time.perf_counter() - start,
            )

        final_wav = np.concatenate(
            generated_wavs
        )

        sf.write(
            str(output_path),
            final_wav,
            expected_sample_rate,
        )

        return output_path

    @staticmethod
    def normalize_wav(wav):

        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()

        if hasattr(wav, "ndim") and wav.ndim > 1:
            wav = wav.squeeze()

        return wav.copy()