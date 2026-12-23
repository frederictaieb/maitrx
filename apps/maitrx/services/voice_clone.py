from collections import OrderedDict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from qwen_tts import VoiceClonePromptItem

from apps.maitrx.runtime.qwen_runtime import QwenRuntime
from apps.shared.logger import get_logger


logger = get_logger(__name__)

MAX_CACHED_PROMPTS = 16


class VoiceCloneService:

    def __init__(
        self,
        runtime: QwenRuntime,
    ):
        self.runtime = runtime

        # Cache en mémoire du worker : les plus anciennes références
        # non utilisées sont supprimées lorsque la limite est atteinte.
        self._prompt_cache: OrderedDict[
            tuple[str, str], list[VoiceClonePromptItem]
        ] = OrderedDict()

    def clear_cache(self) -> None:

        count = len(self._prompt_cache)
        self._prompt_cache.clear()

        logger.info(
            "VOICE_PROMPT_CACHE_CLEARED entries=%s",
            count,
        )

    def get_cached_prompt(
        self,
        ref_text: str,
        audio_hash: str,
    ) -> list[VoiceClonePromptItem] | None:

        start = perf_counter()
        cache_key = (audio_hash, ref_text)

        prompt = self._prompt_cache.get(cache_key)

        if prompt is None:
            return None

        self._prompt_cache.move_to_end(cache_key)

        logger.info(
            "VOICE_PROMPT_CACHE_HIT duration=%.3fs entries=%s",
            perf_counter() - start,
            len(self._prompt_cache),
        )

        return prompt

    def create_prompt(
        self,
        ref_text: str,
        ref_audio_path: str | Path,
    ) -> list[VoiceClonePromptItem]:

        # Le temps de chargement du modèle est déjà mesuré dans QwenRuntime.
        model = self.runtime.get_model()
        start = perf_counter()

        # L'API enregistre chaque référence dans un nouveau fichier
        # temporaire. Son chemin ne permet donc pas d'identifier la voix.
        with Path(ref_audio_path).open("rb") as audio_file:
            audio_hash = file_digest(audio_file, "sha256").hexdigest()

        cache_key = (audio_hash, ref_text)

        cached_prompt = self.get_cached_prompt(
            ref_text=ref_text,
            audio_hash=audio_hash,
        )

        if cached_prompt is not None:
            return cached_prompt

        # Aucune référence identique en cache : traitement habituel.
        prompt = model.create_voice_clone_prompt(
            ref_text=ref_text,
            ref_audio=str(ref_audio_path),
            x_vector_only_mode=False,
        )

        self._prompt_cache[cache_key] = prompt

        if len(self._prompt_cache) > MAX_CACHED_PROMPTS:
            self._prompt_cache.popitem(last=False)

        logger.info(
            "VOICE_PROMPT_CACHE_MISS duration=%.3fs entries=%s",
            perf_counter() - start,
            len(self._prompt_cache),
        )

        return prompt
