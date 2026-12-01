from pydantic import ValidationError

def validate_relations(raw, relation_model, document):
    valid = []
    invalid = []

    if not isinstance(raw, dict):
        raise ValueError("Invalid response structure")

    relations = raw.get("relations")

    if not isinstance(relations, list):
        raise ValueError("Relation must list")

    for item in relations:
        try:
            relation = relation_model.model_validate(item)

            if not relation.predicate.strip():
                raise ValueError("No Predicate")
            if not relation.evidence.strip():
                raise ValueError("No Evidence")
            if relation.evidence not in document:
                raise ValueError("Evidence not in Document")

            valid.append(relation.model_dump())

        except (ValidationError, ValueError) as error:
            invalid.append({"relation": item, "error": str(error)})

    return valid, invalid