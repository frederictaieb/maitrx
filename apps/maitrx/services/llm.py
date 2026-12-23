# apps/maitrx/services/llm.py

import json

import httpx

from fastapi import HTTPException

from apps.maitrx.config import (
    OLLAMA_URL,
    OLLAMA_MODEL,
)
from apps.maitrx.models.llm import build_message
from apps.maitrx.schemas.llm import LLMRequest
from apps.shared.logger import get_logger


logger = get_logger(__name__)

MAX_LLM_ATTEMPTS = 3


def clean_llm_response(content: str) -> str:

    if not isinstance(content, str):
        raise ValueError("La réponse du LLM n'est pas une chaîne.")

    phrase = content.strip()

    # Supprimer un éventuel bloc Markdown JSON.
    if phrase.startswith("```"):
        lines = phrase.splitlines()

        if len(lines) < 2 or lines[-1].strip() != "```":
            raise ValueError("Bloc Markdown incomplet.")

        phrase = "\n".join(lines[1:-1]).strip()

    # Certains prompts imposent une réponse JSON.
    if phrase.startswith("{"):

        try:
            data = json.loads(phrase)
        except json.JSONDecodeError as exc:
            raise ValueError("JSON invalide.") from exc

        phrase = data.get("phrase")

        if not isinstance(phrase, str):
            raise ValueError("Le champ 'phrase' doit être une chaîne.")

        phrase = phrase.strip()

    if not phrase:
        raise ValueError("Le LLM a retourné une phrase vide.")

    if "{{" in phrase or "}}" in phrase:
        raise ValueError("Le LLM a conservé une variable non résolue.")

    return phrase


async def generate_phrase(req: LLMRequest) -> str:

    original_message = build_message(req)
    message = original_message

    # Garde-fou volontairement large : il ne détecte pas
    # toutes les hallucinations, mais évite les sorties excessives.
    max_chars = max(300, 3 * (len(req.phrase) + len(req.reponse)))

    async with httpx.AsyncClient(timeout=180.0) as client:

        for attempt in range(1, MAX_LLM_ATTEMPTS + 1):

            payload = {
                "model": OLLAMA_MODEL,
                "stream": False,
                "think": False,
                "messages": [
                    {
                        "role": "system",
                        "content": req.prompt,
                    },
                    {
                        "role": "user",
                        "content": message,
                    },
                ],
            }

            # 1. Erreur technique : ne pas répéter immédiatement l'appel.
            try:
                response = await client.post(
                    f"{OLLAMA_URL.rstrip('/')}/api/chat",
                    json=payload,
                )

                response.raise_for_status()

                if response.status_code != 200:
                    raise ValueError("Statut HTTP Ollama inattendu.")

                content = response.json()["message"]["content"]

            except (
                httpx.HTTPError,
                KeyError,
                ValueError,
                TypeError,
            ) as exc:

                logger.error(
                    "LLM_TECHNICAL_FAILED attempt=%s error_type=%s",
                    attempt,
                    type(exc).__name__,
                )

                raise HTTPException(
                    status_code=502,
                    detail="Erreur technique de génération LLM.",
                ) from exc

            # 2. Réponse invalide : retenter au maximum trois fois au total.
            try:
                phrase = clean_llm_response(content)

                if len(phrase) > max_chars:
                    raise ValueError(
                        f"Texte trop long (maximum {max_chars} caractères)."
                    )

            except ValueError as exc:

                logger.warning(
                    "LLM_CONTENT_INVALID attempt=%s/%s reason=%s",
                    attempt,
                    MAX_LLM_ATTEMPTS,
                    exc,
                )

                if attempt == MAX_LLM_ATTEMPTS:
                    logger.error(
                        "LLM_CONTENT_FAILED attempts=%s",
                        MAX_LLM_ATTEMPTS,
                    )

                    raise HTTPException(
                        status_code=502,
                        detail="Réponse LLM invalide après trois tentatives.",
                    ) from exc

                # Repartir du prompt original, sans accumuler les
                # réponses incorrectes dans le contexte.
                message = original_message + f"""

CORRECTION OBLIGATOIRE :
La réponse précédente est invalide pour la raison suivante :
{exc}

Réécris à nouveau uniquement le texte demandé.
Respecte les consignes et le format du prompt système.
Ne conserve aucune variable entre doubles accolades.
Ne renvoie aucun commentaire.
"""
                continue

            logger.info(
                "LLM_OK attempt=%s/%s chars=%s",
                attempt,
                MAX_LLM_ATTEMPTS,
                len(phrase),
            )

            return phrase
