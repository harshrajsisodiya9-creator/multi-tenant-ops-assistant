from __future__ import annotations

import json
import logging
import re

from app.graph.data_access import (
    get_customer_orders,
    get_order_scoped,
    get_refund_count_30d,
    get_tenant_info,
)
from app.graph.nodes.pre_check import CONVERSATIONAL_INTENTS
from app.graph.policy_gate import GateContext, ORDER_INTENTS, evaluate_policy
from app.graph.schemas import IntentResult, PolicyDecision, RouterOutput, SubIntent
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

GATE_SKIP_INTENTS = CONVERSATIONAL_INTENTS | {"faq"}
COMPLAINT_SKIP_WITHOUT_ESCALATION = True
ORDER_REFERENCE_PATTERN = re.compile(
    r"\b(?:it|this|that|this order|that order|the same order)\b", re.IGNORECASE,
)

_STOP_WORDS = {"the", "and", "for", "with", "from", "this", "that", "plus", "set", "box", "kit"}


def _product_matches_message(product_name: str, message_lower: str) -> bool:
    keywords = [w.lower() for w in product_name.split() if len(w) > 3 and w.lower() not in _STOP_WORDS]
    message_words = set(message_lower.split())
    return any(kw in message_words or kw.rstrip("s") in {w.rstrip("s") for w in message_words} for kw in keywords)


def _resolve_order_entity(
    tenant_id: str,
    customer_id: str,
    intent: str,
    entities: dict,
    user_message: str,
    active_order_id: str | None = None,
) -> tuple[dict, PolicyDecision | None]:
    if intent not in ORDER_INTENTS or entities.get("order_id"):
        return entities, None

    # Resolve short references from server-side conversation state. Validate
    # ownership and tenant scope again before attaching the ID to this intent.
    if ORDER_REFERENCE_PATTERN.search(user_message):
        active_order = (
            get_order_scoped(tenant_id, customer_id, active_order_id)
            if active_order_id else None
        )
        if active_order:
            return {**entities, "order_id": active_order["order_id"]}, None

    if not customer_id:
        return entities, None

    customer_orders = get_customer_orders(tenant_id, customer_id)
    if not customer_orders:
        return entities, PolicyDecision(action="clarify", reason_code="NO_ORDERS_FOUND")

    msg_lower = user_message.lower()
    matching = []
    for order in customer_orders:
        if _product_matches_message(order.get("product", ""), msg_lower):
            matching.append(order)
            continue
        for item in order.get("items", []):
            if _product_matches_message(item.get("product", ""), msg_lower):
                matching.append(order)
                break

    if len(matching) == 1:
        return {**entities, "order_id": matching[0]["order_id"]}, None

    if len(matching) > 1:
        summaries = [
            f"{o['order_id']} — {o.get('product', 'unknown')} (₹{o.get('amount', 0):,})"
            for o in matching
        ]
        return entities, PolicyDecision(
            action="clarify",
            reason_code="AMBIGUOUS_ORDER",
            constraints={"matching_orders": summaries},
        )

    if len(customer_orders) == 1:
        return {**entities, "order_id": customer_orders[0]["order_id"]}, None

    return entities, PolicyDecision(
        action="clarify",
        reason_code="MISSING_ORDER_ID",
        constraints={"order_count": len(customer_orders)},
    )


def _expand_multi_order_intents(
    all_intents: list[tuple[str, dict, float]],
) -> list[tuple[str, dict, float]]:
    """Expand order IDs while retaining intents that don't identify an order."""
    return [
        (intent, entities, confidence)
        for intent, entities, confidence, _source_index
        in _expand_multi_order_intents_with_source(all_intents)
    ]


def _entity_order_ids(entities: dict) -> list[str]:
    """Return unique normalized order IDs carried by one intent."""
    raw_ids = []
    order_id = entities.get("order_id")
    if order_id:
        raw_ids.append(order_id)
    raw_ids.extend(entities.get("all_order_ids") or [])
    return list(dict.fromkeys(str(order_id).upper() for order_id in raw_ids if order_id))


def _entities_for_order(entities: dict, order_id: str) -> dict:
    clean = {key: value for key, value in entities.items() if key != "all_order_ids"}
    clean["order_id"] = order_id
    return clean


def _expand_multi_order_intents_with_source(
    all_intents: list[tuple[str, dict, float]],
) -> list[tuple[str, dict, float, int]]:
    """Expand each intent's order IDs and retain its source for conditional routing.

    The primary intent's ``all_order_ids`` may include IDs extracted from the
    whole message. If a sub-intent explicitly claims one of those extra IDs,
    assign it to that sub-intent rather than cloning the primary intent onto it.
    Keep distinct source intents for the same order; they represent distinct
    customer requests.
    """
    if not all_intents:
        return []

    primary_intent, primary_entities, primary_confidence = all_intents[0]
    primary_ids = _entity_order_ids(primary_entities)
    primary_order_id = (
        str(primary_entities["order_id"]).upper()
        if primary_entities.get("order_id") else (primary_ids[0] if primary_ids else None)
    )

    # Sub-intents with explicit order IDs claim matching message-level extras
    # from the primary entity list. Their own additional IDs are expanded too.
    claimed_primary_extras: set[str] = set()
    expanded_sub_intents: list[tuple[str, dict, float, int]] = []
    for source_index, (intent, entities, confidence) in enumerate(all_intents[1:], start=1):
        order_ids = _entity_order_ids(entities)
        if not order_ids:
            expanded_sub_intents.append((intent, dict(entities), confidence, source_index))
            continue

        for order_id in order_ids:
            expanded_sub_intents.append(
                (intent, _entities_for_order(entities, order_id), confidence, source_index),
            )
            if order_id != primary_order_id and order_id in primary_ids:
                claimed_primary_extras.add(order_id)

    expanded_primary: list[tuple[str, dict, float, int]] = []
    primary_ids_to_process = [
        order_id for order_id in primary_ids
        if order_id == primary_order_id or order_id not in claimed_primary_extras
    ]
    if primary_ids_to_process:
        for order_id in primary_ids_to_process:
            expanded_primary.append(
                (
                    primary_intent,
                    _entities_for_order(primary_entities, order_id),
                    primary_confidence,
                    0,
                ),
            )
    else:
        primary_clean = {
            key: value for key, value in primary_entities.items()
            if key != "all_order_ids"
        }
        expanded_primary.append((primary_intent, primary_clean, primary_confidence, 0))

    return expanded_primary + expanded_sub_intents


def _dedupe_expanded_intents(
    expanded_intents: list[tuple[str, dict, float, int]],
    conditional_data: dict | None,
) -> list[tuple[str, dict, float, int]]:
    """Remove duplicate router outputs for the same operation and condition.

    Keep entity differences and distinct conditions because they may represent
    separate requests. If an unconditional duplicate follows a conditional
    primary request for the same operation, retain the conditional request so
    the duplicate cannot bypass its guard.
    """
    deduped: list[tuple[str, dict, float, int]] = []
    seen_conditions: dict[str, set[str]] = {}

    for intent, entities, confidence, source_index in expanded_intents:
        condition = conditional_data if source_index == 0 else None
        if intent in ORDER_INTENTS and entities.get("order_id"):
            # Current order executors operate on the whole order. Incidental
            # extracted fields must not turn the same intent/order into a
            # second graph branch.
            operation_entities = {"order_id": entities["order_id"]}
        else:
            operation_entities = entities
        operation_key = json.dumps(
            [intent, operation_entities],
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        condition_key = json.dumps(
            condition, sort_keys=True, separators=(",", ":"), default=str,
        )
        prior_conditions = seen_conditions.setdefault(operation_key, set())

        if condition_key in prior_conditions:
            continue
        if condition is None and any(key != "null" for key in prior_conditions):
            # A duplicate unconditional branch must not bypass a conditional
            # primary branch for the same intent and entities.
            continue

        prior_conditions.add(condition_key)
        deduped.append((intent, entities, confidence, source_index))

    return deduped


def _build_gate_context(
    tenant_id: str,
    customer_id: str,
    tenant_info: dict,
    intent: str,
    entities: dict,
    confidence: float,
    escalation_signals: list[str],
) -> GateContext:
    order = None
    order_id = entities.get("order_id")
    if order_id and customer_id:
        order = get_order_scoped(tenant_id, customer_id, order_id)

    refund_count = 0
    if customer_id:
        refund_count = get_refund_count_30d(tenant_id, customer_id)

    ro = RouterOutput(
        intent=intent,
        entities=entities,
        confidence=confidence,
        escalation_signals=escalation_signals,
    )

    return GateContext(
        tenant_id=tenant_id,
        tenant_active=tenant_info.get("active", True),
        router_output=ro,
        customer_id=customer_id,
        order=order,
        refund_count_30d=refund_count,
    )


def _skip_gate(intent: str, escalation_signals: list[str]) -> PolicyDecision | None:
    if intent in GATE_SKIP_INTENTS:
        reason_map = {
            "faq": "FAQ_ALLOWED",
            "greeting": "GREETING_ALLOWED",
            "thanks": "THANKS_ALLOWED",
            "chitchat": "CHITCHAT_ALLOWED",
            "goodbye": "GOODBYE_ALLOWED",
        }
        return PolicyDecision(
            action="allow",
            reason_code=reason_map[intent],
        )

    if intent == "complaint" and not escalation_signals:
        return PolicyDecision(
            action="allow",
            reason_code="COMPLAINT_ALLOWED",
        )

    return None


def policy_fan_out_node(state: AgentState) -> dict:
    if state.get("pre_check_bail"):
        return {}

    router_output = RouterOutput(**state["router_output"])
    tenant_id = state["tenant_id"]
    customer_id = state.get("customer_id") or ""

    conditional_data = router_output.conditional.model_dump() if router_output.conditional else None

    all_intents: list[tuple[str, dict, float]] = [
        (router_output.intent, router_output.entities, router_output.confidence),
    ]
    for sub in router_output.sub_intents:
        all_intents.append((sub.intent, sub.entities, sub.confidence))

    expanded_intents = _dedupe_expanded_intents(
        _expand_multi_order_intents_with_source(all_intents),
        conditional_data,
    )

    try:
        tenant_info = get_tenant_info(tenant_id) or {"active": True}
    except Exception:
        logger.exception("Could not load tenant policy context for tenant '%s'", tenant_id)
        decision = PolicyDecision(action="block", reason_code="POLICY_CHECK_FAILED")
        failed_results = [
            IntentResult(
                intent=intent,
                entities=entities,
                policy_action=decision.action,
                reason_code=decision.reason_code,
                status="pending",
                conditional=conditional_data if source_index == 0 else None,
            ).model_dump()
            for intent, entities, _confidence, source_index in expanded_intents
        ]
        return {
            "intent_results": failed_results,
            "policy_decision": decision.model_dump(),
        }

    intent_results: list[dict] = []
    primary_decision = None

    user_message = state.get("user_message", "")
    # Server-side state set by the response agent; re-validated against
    # tenant and customer scope in _resolve_order_entity before use.
    active_order_id = state.get("active_order_id")

    for intent, entities, confidence, source_index in expanded_intents:
        try:
            skip = _skip_gate(intent, router_output.escalation_signals)
            if skip:
                decision = skip
            else:
                entities, early_clarify = _resolve_order_entity(
                    tenant_id, customer_id, intent, entities, user_message,
                    active_order_id,
                )
                if early_clarify:
                    decision = early_clarify
                else:
                    ctx = _build_gate_context(
                        tenant_id=tenant_id,
                        customer_id=customer_id,
                        tenant_info=tenant_info,
                        intent=intent,
                        entities=entities,
                        confidence=confidence,
                        escalation_signals=router_output.escalation_signals,
                    )
                    decision = evaluate_policy(ctx)
        except Exception:
            logger.exception("Policy evaluation failed for intent '%s'", intent)
            decision = PolicyDecision(action="block", reason_code="POLICY_CHECK_FAILED")

        if source_index == 0 and primary_decision is None:
            primary_decision = decision

        result = IntentResult(
            intent=intent,
            entities=entities,
            policy_action=decision.action,
            reason_code=decision.reason_code,
            constraints=decision.constraints,
            status="pending",
            conditional=conditional_data if source_index == 0 else None,
        )
        intent_results.append(result.model_dump())

    return {
        "intent_results": intent_results,
        "policy_decision": primary_decision.model_dump() if primary_decision else {},
    }
