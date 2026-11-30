import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import { useLiveQuery } from "../hooks";
import { getApiKey } from "../keys";
import type { ChatMessage, CustomerRow, Escalation, TenantSummary } from "../types";
import { CustomerSidebar } from "./CustomerSidebar";
import { EscalationPanel, type Decision } from "./EscalationPanel";

let nextId = 1;
const msg = (role: ChatMessage["role"], text: string): ChatMessage => ({ id: nextId++, role, text });

// Threads live in backend memory, so a restart or redeploy forgets them and the old thread_id is rejected.
const isLostThread = (e: unknown) => (e as ApiError).code === "THREAD_NOT_ACCESSIBLE";

export function ChatPage({ tenant, customer }: { tenant: TenantSummary; customer: CustomerRow }) {
  const apiKey = getApiKey(tenant.name);
  const [token, setToken] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [escalations, setEscalations] = useState<Escalation[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  const add = (m: ChatMessage) => setMessages((prev) => [...prev, m]);

  // Mint a customer JWT (dev only) so the agent and /me see this customer.
  useEffect(() => {
    if (!apiKey) {
      setMessages([msg("system", `No API key set for ${tenant.name}. Set it on the customers page.`)]);
      return;
    }
    let cancelled = false;
    api
      .mintToken(apiKey, tenant.tenant_id, customer.customer_id)
      .then((t) => {
        if (cancelled) return;
        setToken(t);
        setMessages([
          msg("bot", `Hi ${customer.name || customer.customer_id}! I'm the ${tenant.name} support assistant. How can I help?`),
        ]);
      })
      .catch((e: Error) => !cancelled && setMessages([msg("error", `Could not mint a token: ${e.message}`)]));
    return () => {
      cancelled = true;
    };
  }, [apiKey, tenant, customer]);

  const snapshot = useLiveQuery(
    apiKey && token ? (signal) => api.me(apiKey, token, signal) : null,
    5000,
    [apiKey, token],
  );

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy, escalations]);

  const awaitingApproval = escalations.length > 0;
  const canSend = !!token && !busy && !awaitingApproval && input.trim().length > 0;

  async function send() {
    if (!canSend || !token) return;
    const text = input.trim();
    setInput("");
    add(msg("user", text));
    setBusy(true);
    try {
      let data;
      try {
        data = await api.sendMessage(apiKey, token, text, threadId);
      } catch (e) {
        if (!threadId || !isLostThread(e)) throw e;
        add(msg("system", "The server restarted, so this conversation was reset. Your message was sent in a new one."));
        data = await api.sendMessage(apiKey, token, text, null);
      }
      setThreadId(data.thread_id);
      if (data.response) add(msg("bot", data.response));
      if (data.status === "interrupted" && data.escalations?.length) {
        setEscalations(data.escalations);
      }
    } catch (e) {
      const err = e as ApiError;
      add(msg("error", err.status ? `Error ${err.status}: ${err.message}` : err.message));
    } finally {
      setBusy(false);
      snapshot.refresh(); // the agent may have just written to the DB
    }
  }

  async function submitDecisions(decisions: Decision[]) {
    if (!threadId) return;
    setBusy(true);
    try {
      // /agent/resume requires a reviewer-role token; mint one for this console session.
      const reviewerToken = await api.mintToken(apiKey, tenant.tenant_id, customer.customer_id, "reviewer");
      const data = await api.resume(apiKey, reviewerToken, threadId, decisions);
      setEscalations([]);
      const summary = decisions.map((d) => `#${d.index} ${d.action === "approve" ? "approved" : "denied"}`);
      add(msg("system", `Reviewer: ${summary.join(", ")}`));
      if (data.response) add(msg("bot", data.response));
    } catch (e) {
      const code = (e as ApiError).code;
      if (isLostThread(e) || code === "THREAD_NOT_AWAITING_APPROVAL") {
        // The approval no longer exists, so clear the panel; otherwise sending stays blocked.
        setEscalations([]);
        setThreadId(null);
        add(msg("system", "This approval was lost because the server restarted. Please send the request again."));
      } else {
        add(msg("error", `Review failed: ${(e as Error).message}`));
      }
    } finally {
      setBusy(false);
      snapshot.refresh();
    }
  }

  return (
    <div className="chat-layout">
      <CustomerSidebar tenant={tenant} customer={customer} query={snapshot} />

      <section className="chat">
        <div className="chat-head">
          <h2>Support agent</h2>
          {threadId && <span className="mono muted">thread {threadId.slice(0, 10)}…</span>}
        </div>

        <div className="messages" role="log" aria-live="polite">
          {messages.map((m) => (
            <div key={m.id} className={`bubble ${m.role}`}>
              {m.text}
            </div>
          ))}
          {busy && <div className="bubble bot typing">Thinking…</div>}
          {awaitingApproval && (
            <EscalationPanel escalations={escalations} busy={busy} onSubmit={submitDecisions} />
          )}
          <div ref={endRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
        >
          <textarea
            rows={1}
            value={input}
            placeholder={
              awaitingApproval ? "Waiting for the reviewer decision above…" : "Ask about an order, request a refund…"
            }
            disabled={!token || awaitingApproval}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          <button type="submit" disabled={!canSend}>
            Send
          </button>
        </form>
      </section>
    </div>
  );
}
