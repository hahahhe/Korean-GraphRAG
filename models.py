from typing import Literal
from pydantic import BaseModel, ConfigDict, create_model

class EntityResponse(BaseModel):
    entities: list[str]

class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    subject: str
    predicate: str
    object: str
    evidence: str

class SemanticValidationResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    verdict: Literal[
        "supported",
        "partial",
        "unsupported"
    ]

    issues: list[Literal[
        "incorrect_subject",
        "incorrect_object",
        "incorrect_predicate",
        "missing_condition",
        "missing_modality",
        "missing_context",
        "unsupported_inference",
        "other"
    ]]

    atomic: bool

    reason: str

class JointRelationResponse(BaseModel):
    relations: list[Relation]

def create_relation_model(entities: list[str]):
    if not entities:
        raise ValueError("No entities")

    EntityLiteral = Literal[tuple(entities)]

    RelationItem = create_model(
        "RelationItem",
        __base__=Relation,
        subject=(EntityLiteral, ...),
        object=(EntityLiteral, ...)
    )

    RelationResponse = create_model(
        "RelationResponse",
        relations=(list[RelationItem], ...)
    )

    return RelationItem, RelationResponse