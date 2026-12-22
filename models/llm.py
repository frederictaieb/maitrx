
import re

from apps.maitrx.schemas.llm import LLMRequest


VARIABLE_PATTERN = re.compile(
    r"\{\{\s*([A-Z0-9_]+)\s*\}\}"
)


def build_message(req: LLMRequest) -> str:

    variables = VARIABLE_PATTERN.findall(req.phrase)

    variable = (
        "{{" + variables[0] + "}}"
        if variables
        else "Aucune"
    )

    return f"""
MONOLOGUE COMPLET (CONTEXTE UNIQUEMENT) :
{req.monologue}

SEGMENT ORIGINAL À RÉÉCRIRE :
{req.phrase}

VARIABLE CIBLE :
{variable}

RÉPONSE DU SPECTATEUR À INTÉGRER :
{req.reponse}

CONSIGNES :
- Réécris uniquement le segment original.
- Remplace la variable cible en intégrant naturellement la réponse du spectateur.
- Ne laisse aucune variable entre doubles accolades dans le résultat.
- Conserve le sens, le style et la continuité du segment.
- Ne réécris pas le monologue complet.
- Respecte le format de sortie demandé par le prompt système.
""".strip()
