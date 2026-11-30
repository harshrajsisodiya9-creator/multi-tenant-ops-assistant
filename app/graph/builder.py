from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.graph.execution_registry import WRITE_INTENTS
from app.graph.nodes.action_check import action_check_node
from app.graph.nodes.before_router import before_router_node
from app.graph.nodes.conditional_executor import conditional_executor_node
from app.graph.nodes.escalation_handler import escalation_handler_node
from app.graph.nodes.intent_executor import (
    AGENT_INTENTS,
    bail_executor_node,
    knowledge_lookup_node,
    lookup_agent_node,
    merge_results_node,
    quick_resolver_node,
)
from app.graph.nodes.policy_fan_out import policy_fan_out_node
from app.graph.nodes.pre_check import pre_check_node
from app.graph.nodes.response_agent import response_agent_node
from app.graph.nodes.router import router_node
from app.graph.nodes.write_executor import write_executor_node
from app.graph.state import AgentState

# ---------------------------------------------------------------------------
# Routing functions — Literal return types show in LangSmith traces
# ---------------------------------------------------------------------------


def after_pre_check(state: AgentState) -> Literal["bail", "continue"]:
    if state.get("pre_check_bail"):
        return "bail"
    return "continue"


def route_intents(state: AgentState) -> list[Send]:
    """Send() fan-out: one Send per pending intent, dispatched to the right executor."""
    sends: list[Send] = []
    base = {
        "tenant_id": state["tenant_id"],  # type: ignore
        "customer_id": state.get("customer_id"),
        "user_message": state["user_message"],  # type: ignore
        "conversation_id": state.get("conversation_id", ""),
        "conversation_history": state.get("conversation_history", []),
        "customer_context": state.get("customer_context", {}),
        "orders_context": state.get("orders_context", []),
    }

    for index, result in enumerate(state.get("intent_results") or []):
        if result.get("status") != "pending":
            continue

        # Keep the position from the original intent list so the merge node can
        # restore graph branch results to router order after parallel execution.
        payload = {**base, "current_intent": {**result, "_fanout_index": index}}
        action = result["policy_action"]
        intent = result["intent"]
        has_conditional = bool(result.get("conditional"))

        if action == "allow" and has_conditional:
            sends.append(Send("conditional_executor", payload))
        elif action == "allow" and intent in WRITE_INTENTS:
            sends.append(Send("write_executor", payload))
        elif action == "allow" and intent in AGENT_INTENTS:
            sends.append(Send("lookup_agent", payload))
        elif action == "allow" and intent in ("faq", "complaint"):
            sends.append(Send("knowledge_lookup", payload))
        else:
            sends.append(Send("quick_resolver", payload))

    return sends


def after_merge(
    state: AgentState,
) -> Literal["needs_action_check", "skip_action_check"]:
    if state.get("has_tool_calls"):
        return "needs_action_check"
    return "skip_action_check"


def after_response_agent(state: AgentState) -> Literal["complete", "needs_escalation"]:
    if state.get("response_phase") == "partial":
        return "needs_escalation"
    return "complete"


def after_escalation(
    state: AgentState,
) -> Literal["hitl_action_check", "follow_up", "end"]:
    if state.get("response_phase") != "follow_up":
        return "end"
    results = state.get("intent_results") or []
    has_hitl_writes = any(
        r.get("_newly_resolved") and r.get("tool_calls")
        for r in results
    )
    if has_hitl_writes:
        return "hitl_action_check"
    return "follow_up"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # --- nodes ---
    graph.add_node("before_router", before_router_node)
    graph.add_node("router", router_node)
    graph.add_node("pre_check", pre_check_node)
    graph.add_node("bail_executor", bail_executor_node)
    graph.add_node("policy_fan_out", policy_fan_out_node)
    graph.add_node("lookup_agent", lookup_agent_node)
    graph.add_node("write_executor", write_executor_node)
    graph.add_node("conditional_executor", conditional_executor_node)
    graph.add_node("knowledge_lookup", knowledge_lookup_node)
    graph.add_node("quick_resolver", quick_resolver_node)
    graph.add_node("merge_results", merge_results_node)
    graph.add_node("action_check", action_check_node)
    graph.add_node("response_agent", response_agent_node)
    graph.add_node("escalation_handler", escalation_handler_node)
    graph.add_node("hitl_action_check", action_check_node)
    graph.add_node("follow_up_response", response_agent_node)

    # --- edges ---
    graph.add_edge(START, "before_router")
    graph.add_edge("before_router", "router")
    graph.add_edge("router", "pre_check")

    # 1) after pre_check: bail or continue to policy
    graph.add_conditional_edges(
        "pre_check",
        after_pre_check,
        {
            "bail": "bail_executor",
            "continue": "policy_fan_out",
        },
    )

    # bail path goes straight to response_agent
    graph.add_edge("bail_executor", "response_agent")

    # 2) after policy_fan_out: Send() fan-out per intent
    graph.add_conditional_edges("policy_fan_out", route_intents)

    # all executor branches converge at merge_results
    graph.add_edge("lookup_agent", "merge_results")
    graph.add_edge("write_executor", "merge_results")
    graph.add_edge("conditional_executor", "merge_results")
    graph.add_edge("knowledge_lookup", "merge_results")
    graph.add_edge("quick_resolver", "merge_results")

    # 3) after merge: action_check needed?
    graph.add_conditional_edges(
        "merge_results",
        after_merge,
        {
            "needs_action_check": "action_check",
            "skip_action_check": "response_agent",
        },
    )
    graph.add_edge("action_check", "response_agent")

    # 4) after response_agent: done or escalation?
    graph.add_conditional_edges(
        "response_agent",
        after_response_agent,
        {
            "complete": END,
            "needs_escalation": "escalation_handler",
        },
    )

    # 5) after escalation: verify writes, then follow-up response, or end?
    graph.add_conditional_edges(
        "escalation_handler",
        after_escalation,
        {
            "hitl_action_check": "hitl_action_check",
            "follow_up": "follow_up_response",
            "end": END,
        },
    )
    graph.add_edge("hitl_action_check", "follow_up_response")
    graph.add_edge("follow_up_response", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)  # type: ignore
