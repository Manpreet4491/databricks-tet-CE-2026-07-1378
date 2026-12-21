"""TravelCo Travel & Hospitality Assistant - chat UI over the deployed MLflow
model serving endpoint.

The endpoint name is read from the app configuration (ENDPOINT_NAME env var,
set in app.yaml). Authentication uses the Databricks App's own service
principal automatically through WorkspaceClient() environment credentials -
no tokens are stored in code.

For every answer the app displays:
  * the answer text
  * its sources grouped by evidence type (warehouse data / policy docs / web)
  * the agents and tools that produced it
  * clear status and error messages (endpoint timeout, missing permission,
    endpoint not found, tool/service unavailable)
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "travel-assistant")
QUERY_TIMEOUT_S = 180

EVIDENCE_GROUP_LABELS = {
    "internal_data": "📊 Internal warehouse data",
    "internal_policy": "📚 Internal policy documents",
    "external": "🌐 External / web research",
}

# Maps tool names reported by the agent to the LangGraph node (agent) that owns them.
TOOL_AGENT_HINTS = [
    ("readonly_sql", "analytics_sql"),
    ("booking_summary", "analytics"),
    ("payment_position", "analytics"),
    ("vector_search", "knowledge"),
    ("search_policies", "knowledge"),
    ("wikipedia", "research"),
    ("web_search", "research"),
    ("cancel", "action_guard"),
    ("refund", "action_guard"),
    ("change", "action_guard"),
]


@st.cache_resource
def get_client() -> WorkspaceClient:
    """WorkspaceClient picks up the app service principal's OAuth credentials
    from the runtime environment (DATABRICKS_CLIENT_ID/SECRET) - never tokens."""
    return WorkspaceClient()


def infer_agents(tools_used) -> list:
    joined = " ".join(tools_used or []).lower()
    agents = []
    for hint, agent in TOOL_AGENT_HINTS:
        if hint in joined and agent not in agents:
            agents.append(agent)
    return agents or ["supervisor", "synthesize"]


def call_endpoint(question: str) -> dict:
    """POST the chat message to the endpoint's invocations API as the app's
    service principal. Custom pyfunc dict responses are preserved (the SDK's
    query() helper drops them). Runs in a worker thread with a hard timeout so
    an unresponsive endpoint surfaces as a clear, friendly error."""
    w = get_client()

    def _call():
        # api_client.do prepends /api/2.0 itself and returns the response dict
        # directly, so the path must NOT carry the /api/2.0 prefix.
        return w.api_client.do(
            "POST",
            f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
            body={"messages": [{"role": "user", "content": question}]},
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_call)
        try:
            return future.result(timeout=QUERY_TIMEOUT_S)
        except _FutureTimeout:
            future.cancel()
            raise TimeoutError(
                f"endpoint '{ENDPOINT_NAME}' did not respond within "
                f"{QUERY_TIMEOUT_S}s. Scale-to-zero endpoints may be "
                "cold-starting - please try again in a minute."
            )


def render_answer_meta(meta: dict) -> None:
    """Sources grouped by evidence type, then agents and tools used."""
    evidence = meta.get("evidence") or []
    groups: dict = {}
    for ev in evidence:
        groups.setdefault((ev.get("tag") or "other"), []).append(ev.get("source") or "")
    if groups:
        st.markdown("**Sources by evidence type**")
        for tag, sources in groups.items():
            st.markdown(f"*{EVIDENCE_GROUP_LABELS.get(tag, '🔎 ' + tag)}*")
            for source in sources:
                st.markdown(f"  - {source}")

    tools = meta.get("tools_used") or []
    agents = meta.get("agents") or []
    if tools or agents:
        col_agents, col_tools = st.columns(2)
        with col_agents:
            st.markdown("**Agents used**")
            for agent in agents:
                st.markdown(f"- `{agent}`")
        with col_tools:
            st.markdown("**Tools used**")
            for tool in tools:
                st.markdown(f"- `{tool}`")

    trace = meta.get("trace_id")
    if trace and trace != "unavailable":
        st.caption(f"Trace: `{trace}`")


# ---------------------------------------------------------------- UI ----
st.set_page_config(page_title="TravelCo Assistant", page_icon="🧭", layout="wide")

with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown(f"- Endpoint: `{ENDPOINT_NAME}` (from app config)")
    st.markdown("- Auth: this app's service principal (no tokens in code)")
    if st.button("Check endpoint status"):
        try:
            ep = get_client().serving_endpoints.get(ENDPOINT_NAME)
            ready = str(ep.state.ready).split(".")[-1]
            version = ep.config.served_entities[0].entity_version
            model = ep.config.served_entities[0].entity_name
            if ready == "READY":
                st.success(f"Endpoint READY - serving `{model}` v{version}")
            else:
                st.warning(f"Endpoint state: {ready} (not ready yet)")
        except DatabricksError as exc:
            st.error(f"Cannot read endpoint status: {str(exc).splitlines()[0][:300]}")

st.title("🧭 TravelCo Travel & Hospitality Assistant")
st.caption(
    "Ask about bookings, payments, hotel policies, analytics or destinations. "
    f"Answers come from the deployed assistant via endpoint `{ENDPOINT_NAME}`."
)

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        elif msg.get("error"):
            st.error(msg["content"])
        else:
            st.markdown(msg["content"])
            render_answer_meta(msg.get("meta", {}))
            if msg.get("seconds") is not None:
                st.success(f"Answered in {msg['seconds']:.1f}s via `{ENDPOINT_NAME}`")

prompt = st.chat_input("Ask the assistant…")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Asking `{ENDPOINT_NAME}`…"):
            started = time.time()
            try:
                body = call_endpoint(prompt)
                meta = {
                    "evidence": body.get("evidence", []),
                    "tools_used": body.get("tools_used", []),
                    "agents": infer_agents(body.get("tools_used")),
                    "trace_id": body.get("trace_id"),
                }
                answer = body.get("response") or "_The assistant returned an empty answer._"
                seconds = time.time() - started
                st.markdown(answer)
                render_answer_meta(meta)
                st.success(f"Answered in {seconds:.1f}s via `{ENDPOINT_NAME}`")
                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "meta": meta, "seconds": seconds}
                )
            except TimeoutError as exc:
                message = f"⏱️ **Endpoint timeout.** {exc}"
                st.error(message)
                st.session_state.history.append(
                    {"role": "assistant", "content": message, "error": True}
                )
            except DatabricksError as exc:
                code = str(getattr(exc, "error_code", None) or "DATABRICKS_ERROR")
                detail = str(exc).splitlines()[0][:400]
                code_upper = code.upper() + " " + detail.upper()
                if "PERMISSION" in code_upper or "403" in code_upper:
                    friendly = (
                        "This app's service principal does not have CAN_QUERY on "
                        f"endpoint '{ENDPOINT_NAME}'. Ask the admin to grant it, then retry."
                    )
                elif "NOT_FOUND" in code_upper or "404" in code_upper:
                    friendly = f"Endpoint '{ENDPOINT_NAME}' was not found in this workspace."
                else:
                    friendly = detail
                message = f"❌ **{code}** - {friendly}"
                st.error(message)
                st.session_state.history.append(
                    {"role": "assistant", "content": message, "error": True}
                )
            except Exception as exc:  # noqa: BLE001 - show a clear generic failure
                message = (
                    "❌ **Unexpected error.** The assistant or one of its tools is "
                    f"currently unavailable: {type(exc).__name__}: {str(exc)[:400]}"
                )
                st.error(message)
                st.session_state.history.append(
                    {"role": "assistant", "content": message, "error": True}
                )
