from llm import generate
from models import EntityResponse
from pathlib import Path

def _get_prompt() -> str:
    return Path("prompt/entities.txt").read_text(encoding="utf-8")

def extract_entities(document: str, recorder) -> list[str]:
    prompt = f"""
{_get_prompt()}
    
문서: 
{document}
"""

    raw = generate(
        prompt, 
        EntityResponse,
        recorder=recorder,
        stage="entity_extraction"
    )

    result = EntityResponse.model_validate(raw)

    entities = list(dict.fromkeys(entity.strip() for entity in result.entities if entity.strip()))

    return entities