
import json
from pathlib import Path

from join_extractor import extract_triples
from models import Relation
from validator import validate_relations
from experiment import ExperimentRecorder


def run_pipeline(document: str, recorder):

    # 1. Joint Extraction
    raw = extract_triples(document, recorder)

    # 2. Validation
    valid, invalid = validate_relations(
        raw, Relation, document
    )

    print(f"\nValid relations: {len(valid)}")
    print(f"Invalid relations: {len(invalid)}")

    # 3. Remove exact duplicate relations
    unique = {
        (
            r["subject"],
            r["predicate"],
            r["object"],
            r["evidence"]
        ): r for r in valid
    }

    relations = list(unique.values())

    # 4. Entity Collection
    entities = list(dict.fromkeys(
        entity
        for relation in relations
        for entity in (
            relation["subject"],
            relation["object"]
        )
    ))

    print("\n=== Extracted Entities ===")
    for entity in entities:
        print(entity)

    # 5. Return Graph
    return {
        "entities": entities,
        "relations": relations,
        "initial_invalid": invalid,
        "unresolved": invalid.copy()
    }


if __name__ == "__main__":

    document = Path("data/document.txt").read_text(
        encoding="utf-8"
    )

    recorder = ExperimentRecorder(
        name="J1_Join_Extraction",
        description="Join extractions",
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
