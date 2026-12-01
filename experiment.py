
import json
import hashlib

from pathlib import Path
from datetime import datetime


class ExperimentRecorder:

    def __init__(self, name, description, document):

        now = datetime.now().astimezone()
        timestamp = now.strftime("%Y%m%d_%H%M%S_%f")

        self.run_id = f"{name}_{timestamp}"
        self.path = Path("experiments") / self.run_id

        self.path.mkdir(parents=True, exist_ok=False)

        self.data = {
            "experiment": {
                "id": self.run_id,
                "name": name,
                "description": description,
                "created_at": now.isoformat(),
                "status": "running"
            },
            "document": {
                "text": document,
                "sha256": hashlib.sha256(
                    document.encode("utf-8")
                ).hexdigest()
            },
            "llm_calls": [],
            "graph": {},
            "metrics": {},
            "evaluation": {}
        }

        self.save()

    def save(self):

        path = self.path / "experiment.json"

        path.write_text(
            json.dumps(
                self.data,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    def begin_call(self, stage, model, options, prompt, schema):

        call = {
            "stage": stage,
            "model": model,
            "options": options,
            "prompt": prompt,
            "schema": schema,
            "status": "running"
        }

        self.data["llm_calls"].append(call)
        self.save()

        return call

    def end_call(self, call, **result):

        call.update(result)
        self.save()

    def finish(self, result):

        entities = result["entities"]
        relations = result["relations"]

        predicates = sorted({
            r["predicate"]
            for r in relations
        })

        used_entities = {
            entity
            for r in relations
            for entity in (r["subject"], r["object"])
        }

        unused_entities = sorted(
            set(entities) - used_entities
        )

        self.data["graph"] = {
            "entities": entities,
            "predicates": predicates,
            "relations": relations,
            "unused_entities": unused_entities,
            "initial_invalid": result.get(
                "initial_invalid", []
            ),
            "unresolved": result.get(
                "unresolved", []
            )
        }

        self.data["metrics"] = {
            "entity_count": len(entities),
            "predicate_count": len(predicates),
            "relation_count": len(relations),
            "used_entity_count": len(used_entities),
            "unused_entity_count": len(unused_entities),
            "initial_invalid_count": len(
                result.get("initial_invalid", [])
            ),
            "unresolved_count": len(
                result.get("unresolved", [])
            ),
            "llm_call_count": len(
                self.data["llm_calls"]
            ),
            "total_llm_time_sec": round(
                sum(
                    call.get("elapsed_sec", 0)
                    for call in self.data["llm_calls"]
                ),
                3
            )
        }

        self.export_graph(entities, relations)

        self.data["experiment"]["status"] = "completed"

        self.save()

    def export_graph(self, entities, relations):

        def quote(value):
            return json.dumps(value, ensure_ascii=False)

        lines = [
            "digraph KnowledgeGraph {",
            "    rankdir=LR;"
        ]

        for entity in entities:
            lines.append(f"    {quote(entity)};")

        for relation in relations:

            s = quote(relation["subject"])
            p = quote(relation["predicate"])
            o = quote(relation["object"])

            lines.append(
                f"    {s} -> {o} [label={p}];"
            )

        lines.append("}")

        (self.path / "graph.dot").write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

    def fail(self, error):

        self.data["experiment"]["status"] = "failed"
        self.data["experiment"]["error"] = str(error)

        self.save()
