
import json
import sys

from pathlib import Path
from collections import Counter

from experiment import ExperimentRecorder
from semantic_validator import validate_relations_semantically


if __name__ == "__main__":

    baseline_path = Path(sys.argv[1])

    baseline = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )

    document = baseline["document"]["text"]
    graph = baseline["graph"]
    relations = graph["relations"]

    recorder = ExperimentRecorder(
        name="E1_Semantic_Validation",
        description=(
            "Evaluate semantic correctness of "
            "relations extracted in Experiment D1."
        ),
        document=document
    )

    try:
        results = validate_relations_semantically(
            document,
            relations,
            recorder
        )

        counts = Counter(
            result["validation"]["verdict"]
            for result in results
        )

        metrics = {
            "total_relations": len(relations),
            "supported": counts["supported"],
            "partial": counts["partial"],
            "unsupported": counts["unsupported"],
            "error": counts["error"],
            "non_atomic": sum(
                result["validation"].get("atomic") is False
                for result in results
            )
        }

        recorder.data["evaluation"] = {
            "baseline_id": baseline["experiment"]["id"],
            "semantic_validation": {
                "metrics": metrics,
                "results": results
            }
        }

        # E-1에서는 기존 그래프를 수정하지 않음
        recorder.finish(graph)

        if counts["error"] > 0:
            recorder.data["experiment"]["status"] = (
                "completed_with_errors"
            )
            recorder.save()

        print(json.dumps(
            metrics,
            ensure_ascii=False,
            indent=2
        ))

        print(f"Saved to: {recorder.path}")

    except Exception as error:

        recorder.fail(error)
        raise
