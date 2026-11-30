import { formatMoney } from "../format";
import type { PolicySummary } from "../types";

export function PolicyChips({ policy }: { policy: PolicySummary }) {
  return (
    <div className="chips">
      <span className="chip">
        Auto-refund up to{" "}
        {policy.max_auto_refund == null ? "— (always escalate)" : formatMoney(policy.max_auto_refund)}
      </span>
      {policy.max_refunds_per_customer_30d != null && (
        <span className="chip">{policy.max_refunds_per_customer_30d} refunds / 30 days</span>
      )}
      {policy.refund_always_escalate && <span className="chip warn">Every refund needs review</span>}
      {policy.default_return_window_days != null && (
        <span className="chip">Returns: {policy.default_return_window_days} days default</span>
      )}
      {Object.entries(policy.categories).map(([name, c]) => (
        <span key={name} className={`chip ${c.returns_allowed ? "" : "muted-chip"}`}>
          {name}: {c.returns_allowed ? `${c.return_window_days ?? "?"}d returns` : "no returns"}
        </span>
      ))}
    </div>
  );
}
