from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

INTENT_TYPES = Literal[
    "faq",
    "order_status",
    "refund",
    "cancel_order",
    "complaint",
    "out_of_scope",
    "greeting",
    "thanks",
    "chitchat",
    "goodbye",
]

CONDITION_FIELDS = Literal[
    "order_status",
    "fulfillment_status",
    "is_refundable",
    "is_return_eligible",
]

CONDITION_OPERATORS = Literal[
    "equals",
    "not_equals",
    "in",
    "not_in",
    "is_true",
    "is_false",
]

REQUEST_TYPES = Literal[
    "conditional_action",
    "conditional_question",
]


class Condition(BaseModel):
    field: CONDITION_FIELDS
    operator: CONDITION_OPERATORS
    value: str | list[str] = ""


class ConditionalAction(BaseModel):
    request_type: REQUEST_TYPES
    condition: Condition


# The router's LLM sometimes emits null for "nothing here", and Groq validates tool-call
# arguments against the JSON schema server-side. These fields therefore accept null in
# the published schema, and a before-validator turns null into the empty value, so the
# Python types stay non-optional and callers never see None.
def _nullable_in_schema(*fields: str):
    def mark(schema: dict, _model: type) -> None:
        for name in fields:
            prop = schema["properties"][name]
            default = prop.pop("default", None)
            schema["properties"][name] = {"anyOf": [prop, {"type": "null"}], "default": default}

    return mark


def _null_to_empty(value, info: ValidationInfo):
    if value is None:
        return [] if info.field_name in ("escalation_signals", "sub_intents") else {}
    return value


class SubIntent(BaseModel):
    model_config = ConfigDict(json_schema_extra=_nullable_in_schema("entities"))

    intent: INTENT_TYPES
    entities: dict = {}
    confidence: float

    coerce_null = field_validator("entities", mode="before")(_null_to_empty)


class RouterOutput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra=_nullable_in_schema("entities", "escalation_signals", "sub_intents")
    )

    intent: INTENT_TYPES
    entities: dict = {}
    confidence: float
    escalation_signals: list[str] = []
    sub_intents: list[SubIntent] = []
    conditional: ConditionalAction | None = None

    coerce_null = field_validator(
        "entities", "escalation_signals", "sub_intents", mode="before"
    )(_null_to_empty)


class PolicyDecision(BaseModel):
    action: Literal["allow", "block", "escalate", "clarify"]
    reason_code: str
    constraints: dict = {}


class IntentResult(BaseModel):
    intent: str
    entities: dict = {}
    policy_action: str
    reason_code: str
    constraints: dict = {}
    domain_result: str = ""
    status: str = "pending"
    tool_calls: list[dict] = []
    conditional: dict | None = None
