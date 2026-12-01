import json
from pathlib import Path

from llm import generate
from models import create_relation_model


def _get_prompt(m) -> str:
    if m == "extract":
        return Path("prompt/relations_extract.txt").read_text(encoding="utf-8")
    elif m == "repair":
        return Path("prompt/relations_repair.txt").read_text(encoding="utf-8")
    
def extract_relations(document: str, entities: list[str], recorder):
    relation_item, relation_response = (create_relation_model(entities))

    prompt = f"""
{_get_prompt("extract")}

Entity 목록: 
{json.dumps(entities, ensure_ascii=False)}

원문: 
{document}
"""

    raw = generate(
        prompt, 
        relation_response,
        recorder=recorder,
        stage="relation_extraction"
    )

    return raw, relation_item, relation_response

def repair_relations(document, entities, invalid_relations, relation_response, recorder):
    prompt = f"""
{_get_prompt("repair")}

Entity 목록: 
{json.dumps(entities, ensure_ascii=False)}

검증 실패 관계:
{json.dumps(invalid_relations, ensure_ascii=False)}

원문: 
{document}
"""

    return generate(prompt, relation_response, recorder=recorder, stage="relation_repair")