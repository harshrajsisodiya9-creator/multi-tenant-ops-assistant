export interface TenantSummary {
  tenant_id: string;
  name: string;
  support_email: string | null;
  customer_count: number;
  order_count: number;
}

export interface CategoryPolicy {
  returns_allowed: boolean;
  return_window_days: number | null;
}

export interface PolicySummary {
  support_email: string | null;
  max_auto_refund: number | null;
  max_refunds_per_customer_30d: number | null;
  refund_always_escalate: boolean;
  default_return_window_days: number | null;
  categories: Record<string, CategoryPolicy>;
}

export interface CustomerRow {
  customer_id: string;
  name: string;
  email: string;
  order_count: number;
}

export interface TenantOverview {
  tenant_id: string;
  name: string;
  policy: PolicySummary;
  customers: CustomerRow[];
}

export interface OrderItem {
  item_id: string;
  product: string;
  category: string;
  amount: number;
  status: string;
}

export interface Order {
  order_id: string;
  product: string;
  category: string;
  amount: number;
  status: string;
  order_date: string | null;
  delivery_date: string | null;
  tracking_number: string | null;
  shipping_carrier: string | null;
  items: OrderItem[];
}

export interface Refund {
  order_id: string;
  amount: number;
  refund_date: string;
}

export interface CustomerSnapshot {
  customer_id: string;
  name: string;
  email: string;
  orders: Order[];
  refunds: Refund[];
  refunds_last_30d: number;
}

export interface Escalation {
  /** Position in the graph's intent_results; /agent/resume decisions must use this. */
  index: number;
  intent: string;
  reason_code?: string;
  domain_result?: string;
  entities?: Record<string, unknown>;
  pending_tool_call?: { tool: string; args?: Record<string, unknown> };
}

export interface AgentResponse {
  response: string;
  thread_id: string;
  status?: "interrupted";
  escalations?: Escalation[];
}

export interface ResumeResponse {
  response: string;
}

export type ChatMessage = {
  id: number;
  role: "user" | "bot" | "system" | "error";
  text: string;
};
