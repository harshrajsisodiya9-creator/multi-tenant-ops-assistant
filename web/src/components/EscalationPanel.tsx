import { useState } from "react";
import type { Escalation } from "../types";

export type Decision = { index: number; action: "approve" | "deny" };

function describe(esc: Escalation): string {
  const call = esc.pending_tool_call;
  if (call) {
    const args = Object.entries(call.args ?? {})
      .map(([k, v]) => `${k}=${String(v)}`)
      .join(", ");
    return `${call.tool}(${args})`;
  }
  const orderId = esc.entities?.order_id;
  return orderId ? `${esc.intent} for ${String(orderId)}` : esc.intent;
}

/**
 * One /agent/resume call resolves the whole interrupt, so every escalation needs a
 * decision before submitting; anything left out would stay pending forever.
 */
export function EscalationPanel({
  escalations,
  busy,
  onSubmit,
}: {
  escalations: Escalation[];
  busy: boolean;
  onSubmit: (decisions: Decision[]) => void;
}) {
  const [choices, setChoices] = useState<Record<number, Decision["action"]>>({});
  const allDecided = escalations.every((e) => choices[e.index]);

  return (
    <div className="escalations">
      <div className="esc-head">
        <h3>Needs human review</h3>
        <span className="muted">Acting as a tenant reviewer</span>
      </div>
      {escalations.map((esc) => (
        <div key={esc.index} className="esc-item">
          <div>
            <div className="strong">{describe(esc)}</div>
            <div className="muted small">
              {esc.reason_code}
              {esc.domain_result ? ` · ${esc.domain_result}` : ""}
            </div>
          </div>
          <div className="segmented" role="group" aria-label={`Decision for ${esc.intent}`}>
            {(["approve", "deny"] as const).map((a) => (
              <button
                key={a}
                type="button"
                className={`${a} ${choices[esc.index] === a ? "selected" : ""}`}
                aria-pressed={choices[esc.index] === a}
                disabled={busy}
                onClick={() => setChoices((c) => ({ ...c, [esc.index]: a }))}
              >
                {a === "approve" ? "Approve" : "Deny"}
              </button>
            ))}
          </div>
        </div>
      ))}
      <div className="esc-actions">
        <button
          disabled={!allDecided || busy}
          onClick={() =>
            onSubmit(escalations.map((e) => ({ index: e.index, action: choices[e.index]! })))
          }
        >
          {busy ? "Submitting…" : "Submit decisions"}
        </button>
      </div>
    </div>
  );
}
