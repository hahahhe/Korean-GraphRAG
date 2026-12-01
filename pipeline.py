import json 
from pathlib import Path

from entity_extractor import extract_entities
from relation_extractor import extract_relations, repair_relations
from validator import validate_relations

def run_pipeline(document: str, recorder):
    # 1. Entity Extraction
    entities = extract_entities(document, recorder)

    print("\n=== Extracted Entities ===")
    for entity in entities:
        print(entity)

    if not entities:
        return {"entities": [], "relations": [], "unresolved": []}


    # 2. Dynamic Pydantic & Relation Extraction
    raw, relation_item, relation_response = (extract_relations(document, entities, recorder))

    # 3. Validation
    valid, invalid = validate_relations(raw, relation_item, document)

    print(f"\nValid relations: {len(valid)}")
    print(f"Invalid relations: {len(invalid)}")

    unresolved = invalid

    # 4. Correction
    if invalid:
        print("\n=== Repairing Relations ===")

        try:
            repaired_raw = repair_relations(document, entities, invalid, relation_response, recorder)

            # 5. Revalidation
            repaired, unresolved = validate_relations(repaired_raw, relation_item, document)

            valid.extend(repaired)

            print(f"Repaired: {len(repaired)}")
            print(f"Failed revalidation: {len(unresolved)}")

        except (ValueError, RuntimeError) as error:
            print(f"Repair Failed: {error}")

    # 6. Remove exact duplicate relations
    unique = {
        (
            r["subject"],
            r["predicate"],
            r["object"],
            r["evidence"]
        ): r for r in valid
    }

    return {
        "entities": entities,
        "relations": list(unique.values()),
        "initial_invalid": invalid,
        "unresolved": unresolved
    }

from experiment import ExperimentRecorder

if __name__ == "__main__":

    document = Path("data/document.txt").read_text(
        encoding="utf-8"
    )

    recorder = ExperimentRecorder(
        name="P3_3_Prompting",
        description="Relation extract prompt - dspy",
        document=document
    )

    try:
        result = run_pipeline(document, recorder)

        recorder.finish(result)
        print("\n=== Experiment Result ===")
        print(json.dumps(
            recorder.data["metrics"],
            ensure_ascii=False,
            indent=2
        ))

        print(f"\nSaved to: {recorder.path}")

    except Exception as error:
        recorder.fail(error)
        raise
