import time
import gc
import math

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

# Qwen3-TTS-12Hz génère une trame audio toutes les 80 ms.
AUDIO_TOKENS_PER_SECOND = 12.5
MAX_TTS_ATTEMPTS = 2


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

            # 15 s pour 1-100 caractères, 25 s pour 101-200, etc.
            max_audio_seconds = (
                5 + 10 * math.ceil(len(chunk) / 100)
            )
            max_new_tokens = math.ceil(
                max_audio_seconds * AUDIO_TOKENS_PER_SECOND
            )

            generation_kwargs = dict(options.to_kwargs())
            generation_kwargs["max_new_tokens"] = max_new_tokens

            for attempt in range(1, MAX_TTS_ATTEMPTS + 1):

                logger.info(
                    "Generating chunk %s/%s attempt=%s/%s "
                    "max_new_tokens=%s",
                    index,
                    len(chunks),
                    attempt,
                    MAX_TTS_ATTEMPTS,
                    max_new_tokens,
                )

                start = time.perf_counter()

                wavs, sample_rate = model.generate_voice_clone(
                    text=chunk,
                    language=language,
                    voice_clone_prompt=voice_clone_prompt,
                    **generation_kwargs,
                )

                inference_seconds = time.perf_counter() - start

                if not len(wavs):
                    raise RuntimeError(
                        f"No audio for chunk {index}"
                    )

                if sample_rate <= 0:
                    raise RuntimeError("Invalid sample rate")

                wav = self.normalize_wav(wavs[0])

                if not wav.size:
                    raise RuntimeError(
                        f"Empty audio for chunk {index}"
                    )

                audio_seconds = wav.size / sample_rate

                # La limite peut produire un WAV tronqué : le modèle ne
                # retourne pas le motif d'arrêt. Rejeter les audios à
                # moins de deux trames du plafond, avec une tolérance
                # d'un échantillon pour les arrondis.
                limit_reached = (
                    audio_seconds >= (
                        (max_new_tokens - 2)
                        / AUDIO_TOKENS_PER_SECOND
                        - 1 / sample_rate
                    )
                )

                del wavs

                if limit_reached:
                    del wav

                gc_start = time.perf_counter()
                gc.collect()
                gc_seconds = time.perf_counter() - gc_start

                gpu_cache_start = time.perf_counter()

                if self.runtime.device == "cuda":
                    torch.cuda.empty_cache()

                elif self.runtime.device == "mps":
                    torch.mps.empty_cache()

                gpu_cache_seconds = time.perf_counter() - gpu_cache_start
                total_seconds = time.perf_counter() - start

                logger.info(
                    "TTS_CHUNK_TIMINGS chunk=%s/%s text_chars=%s "
                    "audio_seconds=%.3f inference=%.3fs gc=%.3fs "
                    "gpu_cache=%.3fs total=%.3fs attempt=%s/%s "
                    "accepted=%s",
                    index,
                    len(chunks),
                    len(chunk),
                    audio_seconds,
                    inference_seconds,
                    gc_seconds,
                    gpu_cache_seconds,
                    total_seconds,
                    attempt,
                    MAX_TTS_ATTEMPTS,
                    not limit_reached,
                )

                if limit_reached:

                    logger.warning(
                        "TTS_LIMIT_HIT chunk=%s/%s text_chars=%s "
                        "audio_seconds=%.3f max_new_tokens=%s "
                        "attempt=%s/%s",
                        index,
                        len(chunks),
                        len(chunk),
                        audio_seconds,
                        max_new_tokens,
                        attempt,
                        MAX_TTS_ATTEMPTS,
                    )

                    if attempt == MAX_TTS_ATTEMPTS:
                        raise RuntimeError(
                            f"TTS length limit reached for chunk {index} "
                            f"after {MAX_TTS_ATTEMPTS} attempts"
                        )

                    continue

                if expected_sample_rate is None:
                    expected_sample_rate = sample_rate

                if sample_rate != expected_sample_rate:
                    raise RuntimeError(
                        "Inconsistent sample rate"
                    )

                generated_wavs.append(wav)

                if attempt > 1:
                    logger.info(
                        "TTS_RETRY_OK chunk=%s/%s attempt=%s/%s",
                        index,
                        len(chunks),
                        attempt,
                        MAX_TTS_ATTEMPTS,
                    )

                logger.info(
                    "Chunk generated in %.2f seconds",
                    total_seconds,
                )

                break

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
