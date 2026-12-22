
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


def clean_llm_response(content: str) -> str:

    phrase = content.strip()

    # Supprimer un éventuel bloc Markdown JSON
    if phrase.startswith("```"):
        lines = phrase.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        phrase = "\n".join(lines).strip()

    # Certains prompts imposent une réponse JSON
    if phrase.startswith("{"):

        data = json.loads(phrase)

        phrase = data["phrase"]

        if not isinstance(phrase, str):
            raise ValueError(
                "Le champ 'phrase' doit être une chaîne."
            )

        phrase = phrase.strip()

    if not phrase:
        raise ValueError(
            "Le LLM a retourné une phrase vide."
        )

    if "{{" in phrase or "}}" in phrase:
        raise ValueError(
            f"Le LLM a conservé une variable non résolue : {phrase}"
        )

    return phrase


async def generate_phrase(req: LLMRequest) -> str:

    message = build_message(req)

    async with httpx.AsyncClient(timeout=180.0) as client:

        for tentative in range(2):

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

            try:
                response = await client.post(
                    f"{OLLAMA_URL.rstrip('/')}/api/chat",
                    json=payload,
                )

                if response.status_code != 200:
                    raise ValueError(
                        f"Ollama HTTP {response.status_code} : "
                        f"{response.text}"
                    )

                content = response.json()["message"]["content"]

                if not isinstance(content, str):
                    raise ValueError(
                        "Réponse Ollama invalide."
                    )

                return clean_llm_response(content)

            except (
                httpx.HTTPError,
                KeyError,
                ValueError,
                TypeError,
            ) as exc:

                # Ne retenter que si le LLM a conservé
                # une variable non résolue.
                variable_non_resolue = (
                    isinstance(exc, ValueError)
                    and "variable non résolue" in str(exc)
                )

                # Autre erreur, ou deuxième tentative échouée
                if not variable_non_resolue or tentative == 1:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Erreur de génération LLM : {exc}",
                    ) from exc

                # Ajouter la réponse incorrecte aux consignes
                # pour la deuxième tentative.
                message += f"""

PREMIÈRE RÉPONSE INCORRECTE :
{content}

CORRECTION OBLIGATOIRE :
La réponse précédente a conservé une variable
entre doubles accolades.

Réécris à nouveau le segment en intégrant
la réponse du spectateur.

Le résultat ne doit contenir aucune variable
entre doubles accolades.

Respecte le format de sortie demandé par le prompt système.
"""
