"""Task 9 - TravelCo Agentic AI: multi-agent orchestration with LangGraph.

Graph:  START -> supervisor -> {analytics | analytics_sql | knowledge | research | action_guard}*
        -> synthesize -> END

The graph state (AgentState) carries at least: messages, the request, detected intents, the plan,
tool calls and results, an evidence list (each item tagged internal_data | internal_policy |
external_research, with a source reference), errors, a confirmation-required flag and the final
answer.

Guardrails implemented in code:
- Booking/payment lookups ONLY via the Unity Catalog functions dev.gold.get_booking_for_customer /
  get_booking_items_for_customer / get_booking_payments_for_customer, which enforce the
  booking<->customer pairing check (customer_sk = md5(customer_id)); unauthorised lookups are
  refused and no booking data is returned.
- Aggregate business questions and alternative-destination options run through a read-only SQL
  tool strictly restricted to the dev.gold schema (SELECT-only, allow-listed tables).
- No tool may change booking or payment data. For cancellations, refunds and changes the agent
  presents the impact and asks for explicit confirmation; even after confirmation it writes ONLY a
  simulated request to dev.ops.agent_action_requests and says the action is simulated.
- Personal data (names, emails, phone numbers, card-like numbers) is masked in traces, logs and
  every stored state entry.
- MLflow Tracing records routing decisions (trace tags) and every tool call (tool spans).

LLM + embeddings are Databricks-hosted Foundation Model APIs invoked via ai_query and the
Vector Search index built in Task 8.

Tool layer (Task 10): booking/payment lookups additionally run through the dev.ai UC tools
get_booking_summary / get_payment_position (via the validated wrappers in agent/tools.py),
policy retrieval has a dev.ai.search_policies keyword fallback for weak vector matches, and
external research goes through tools.wikipedia_search / tools.web_search (secret-backed
provider, hard timeout caps <= 10s, structured error payloads).
"""

import json
import re
import uuid
from datetime import date
from typing import Any, Dict, List, Optional, TypedDict
from urllib.parse import quote

import mlflow
import requests
from mlflow.entities import SpanType

# Task 10 tool layer: validated wrappers for the dev.ai UC tools and the external
# research tools (same directory as this file; sys.path must include it, as the
# notebooks already do).
import tools as tet_tools

# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    messages: List[Dict[str, str]]            # conversation messages
    request: str                              # the user's request
    customer_id: Optional[int]                # detected customer id
    booking_id: Optional[int]                 # detected booking id
    confirmed: bool                           # user explicitly confirmed the action
    detected_intents: List[str]               # detected intents
    plan: List[str]                           # routing decision: intent -> agents -> tools
    remaining_plan: List[str]                 # nodes still to execute
    tool_calls: List[Dict[str, Any]]          # tool calls AND their results
    evidence: List[Dict[str, str]]            # {tag, source, content}; tag in
                                              # {internal_data, internal_policy, external_research}
    errors: List[str]
    confirmation_required: bool
    pending_action: Optional[Dict[str, Any]]
    booking_facts: Optional[Dict[str, Any]]
    booking_items: Optional[List[Dict[str, Any]]]
    booking_payments: Optional[Dict[str, Any]]
    section_texts: Dict[str, Dict[str, Any]]  # labelled synthesis sections
    sql_question: Optional[str]               # focused question for the gold-SQL tool
    final_answer: str


# ---------------------------------------------------------------------------
# Intent-detection patterns (routing rules in code)
# ---------------------------------------------------------------------------
RE_BOOKING_ID = re.compile(r"(?i)\bbooking\s*#?\s*(\d+)")
RE_CUSTOMER_ID = re.compile(r"(?i)\bcustomer\s*#?\s*(\d+)")
RE_VERB_CANCEL = re.compile(r"(?i)\bcancel\w*\b")
RE_VERB_CHANGE = re.compile(r"(?i)\b(change|reschedule|amend|move)\b[^.?!]*\b(dates?|booking|trip|reservation)\b")
RE_VERB_REFUND = re.compile(r"(?i)\brefund\b")
RE_IMPERATIVE = re.compile(
    r"(?i)(\b(cancel|refund|reschedule|change|move)\b[^\n]{0,40}\b(now|please|asap|immediately)\b)"
    r"|(^\s*(cancel|refund|reschedule)\b)"
    r"|(\bi\s+(want|would like|need)\s+to\s+(cancel|refund|reschedule|change|move)\b)"
)
RE_MY = re.compile(r"(?i)\bmy\b")
RE_AGG = re.compile(r"(?i)\b(how many|total|average|avg|revenue|sum of|count of|top\s+\d|kpi|cancellation rate|per destination|by destination|which destinations?)\b")
RE_RESEARCH = re.compile(r"(?i)\b(weather|climate|temperature|best time to visit|monsoon|current|latest|news|travel advisory|visa requirements?|festivals?|events?)\b")
RE_POLICY = re.compile(r"(?i)\b(can|could|may|should|is it|am i|do i|does|policy|policies|charge|charges|fee|fees|penalty|entitled|deposit|points|tier|respond|response|allowed|permitted|free|cancel|refund|change|cover|insurance|visa)\b")
# Alternatives / recommendations intent: combine internal guidelines + gold data +
# external research (the research node also fires for these).
RE_ALTERNATIVES = re.compile(r"(?i)\b(alternatives?|suggestions?|recommend|recommendations?|other (?:destinations?|packages?|options?)|instead)\b")
# A customer only *considering* a consequential action still gets the impact
# summary and an explicit confirmation ask - never a silent execution.
RE_CONSIDERING = re.compile(r"(?i)\b(considering|thinking of|intends? to|wants? to|would like to)\b[^.?!]{0,60}\b(cancel|cancell\w+|change|reschedule|refund)\b")

FORBIDDEN_SQL = re.compile(r"(?i)\b(insert|update|delete|merge|drop|alter|create|grant|revoke|truncate|copy|refresh|optimize|vacuum|cache|uncache|set|use|show|describe|explain)\b")
NON_GOLD_SCHEMA = re.compile(r"(?i)\b(bronze|silver|landing|ai|ops|samples|system)\s*\.")

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,13}\d(?!\d)")

WIKI_API = "https://en.wikipedia.org/w/api.php"
STOPWORDS = {"tell", "me", "the", "a", "an", "and", "or", "there", "is", "are", "was", "were",
             "what", "which", "how", "does", "do", "did", "i", "my", "to", "in", "for", "of",
             "on", "at", "with", "about", "it", "its", "can", "should", "would", "please", "am"}
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
DDG_URL = "https://html.duckduckgo.com/html/"
HTTP_HEADERS = {"User-Agent": "TravelCo-Agent/1.0 (Task9 multi-agent demo)"}

KNOWLEDGE_RULES = """You are TravelCo's Knowledge Agent for customer-service policies.
Answer the user's question using ONLY the numbered passages provided below.
Rules:
1. Use only facts stated in the passages. Never use outside knowledge.
2. Cite the source after every claim as [doc_id, section heading], e.g. [POL-CXL-004, 3. Hotel room cancellations].
3. Precedence: the formal policies (doc_id starting with POL-) prevail over the Customer FAQ (FAQ-GEN-008), which is only a simplified summary. Where passages conflict, give the answer from the POL- document and explicitly disclose the conflict and which document prevails.
4. If the passages do not contain enough information to answer, reply exactly: 'The indexed documents do not contain enough information to answer this.' Do not guess. But if the question has several parts and the passages answer at least one part, answer that part with citations instead of declining.
5. Personal data in the passages is masked (e.g. [NAME_MASKED]). Never attempt to reconstruct or reveal personal data.
"""

DECLINE_PHRASE = "The indexed documents do not contain enough information to answer this."
SECTION_ORDER = ["Booking facts (TravelCo data)", "Alternative options (TravelCo data)", "Policy (internal documents)", "External research"]

# Static snapshot of the dev.gold schema (matches dev.information_schema.columns,
# verified 2026-12-21); fallback for principals that cannot query information_schema.
GOLD_SCHEMA_HINT_STATIC = (
    "dev.gold.dim_customer(customer_sk, customer_id, customer_name, email, phone, address_line1, "
    "home_city_id, city_name, state, postal_code, customer_segment, source_updated_at, "
    "created_ts, updated_ts)\n"
    "dev.gold.dim_date(date_sk, full_date, year, quarter, month, month_name, day_of_month, "
    "day_of_week, day_name, week_of_year, is_weekend)\n"
    "dev.gold.dim_destination(destination_sk, destination_id, destination_name, "
    "destination_type, country_name, region, currency)\n"
    "dev.gold.dim_hotel(hotel_sk, hotel_id, hotel_name, tier, star_rating, base_nightly_rate, "
    "destination_sk, supplier_sk)\n"
    "dev.gold.dim_supplier(supplier_sk, supplier_id, supplier_name, supplier_type, "
    "contract_start_date, destination_sk)\n"
    "dev.gold.fact_booking(booking_id, customer_sk, destination_sk, booking_date, "
    "booking_date_sk, travel_date, travel_date_sk, booking_status, booking_channel, "
    "booking_type, agent_id, cancellation_date, line_value, booking_value)\n"
    "dev.gold.fact_booking_item(booking_item_id, booking_id, product_type, product_name, "
    "product_id, hotel_sk, supplier_sk, service_start_date, nights, quantity, unit_price, "
    "discount_pct, net_amount, rate_type)\n"
    "dev.gold.fact_payment(payment_id, booking_id, payment_type, payment_method, "
    "payment_status, amount, payment_date, payment_date_sk)\n"
    "dev.gold.fact_review(review_id, booking_id, destination_sk, hotel_sk, rating, "
    "review_text, review_date, review_date_sk)\n"
    "dev.gold.kpi_definitions(kpi_name, formula, grain, filters, status_treatment)"
)

# Curated read-only aggregate for the alternatives pattern (supervisor sql_question):
# deterministic, auditable SQL over declared gold tables only. The LLM-generated,
# validated path remains available for all other aggregate questions.
ALTERNATIVES_SQL = """
SELECT d.destination_name, h.hotel_name,
       ROUND(AVG(r.rating), 3) AS avg_rating,
       COUNT(*) AS review_count
FROM dev.gold.fact_review r
JOIN dev.gold.dim_destination d ON r.destination_sk = d.destination_sk
JOIN dev.gold.dim_hotel h ON r.hotel_sk = h.hotel_sk
WHERE year(r.review_date) = 2026
GROUP BY d.destination_name, h.hotel_name
ORDER BY d.destination_name, avg_rating ASC
LIMIT 50
""".strip()


class TravelCoAgent:
    """Supervisor-orchestrated multi-agent assistant (LangGraph StateGraph)."""

    RETRIEVE_COLUMNS = [
        "chunk_id", "doc_id", "doc_title", "doc_type",
        "section_heading", "page_number", "content",
    ]
    # dev.ai.search_policies keyword fallback: only accept passages with at least this
    # many matched keywords, so generic word overlaps can never fabricate an answer.
    KEYWORD_FALLBACK_MIN_HITS = 4

    def __init__(
        self,
        spark,
        llm_endpoint: str = "databricks-meta-llama-3-3-70b-instruct",
        vs_endpoint: str = "tet-rag-endpoint-manpreetsingh",
        vs_index: str = "dev.ai.policy_chunks_index",
        top_k: int = 8,
        relevance_floor: float = 0.35,
        ops_table: str = "dev.ops.agent_action_requests",
    ):
        self.spark = spark
        self.llm_endpoint = llm_endpoint
        self.vs_endpoint = vs_endpoint
        self.vs_index = vs_index
        self.top_k = top_k
        self.relevance_floor = relevance_floor
        self.ops_table = ops_table
        self._pii_extras: List[str] = []
        self._schema_hint: Optional[str] = None
        self.app = None
        from databricks.sdk import WorkspaceClient
        self.w = WorkspaceClient()

    # ------------------------------------------------------------------
    # LLM + PII masking helpers
    # ------------------------------------------------------------------
    @mlflow.trace(name="llm_ai_query", span_type=SpanType.LLM)
    def llm(self, prompt: str) -> str:
        safe = prompt.replace("\\", "\\\\").replace("'", "\\'")
        row = self.spark.sql(
            f"SELECT ai_query('{self.llm_endpoint}', '{safe}') AS out"
        ).first()
        return str(row["out"]) if row and row["out"] else ""

    def _load_pii_extras(self, customer_id: Optional[int]) -> None:
        """Fetch exact PII strings for masking only - never stored in state."""
        self._pii_extras = []
        if customer_id is None:
            return
        try:
            row = self.spark.sql(
                f"SELECT customer_name, email, phone FROM dev.gold.dim_customer "
                f"WHERE customer_id = {int(customer_id)}"
            ).first()
            if row:
                self._pii_extras = [str(v) for v in row if v]
        except Exception:
            pass

    @mlflow.trace(name="mask_pii", span_type=SpanType.TOOL)
    def mask_pii(self, text):
        if text is None:
            return text
        text = str(text)
        text = EMAIL_RE.sub("[EMAIL_MASKED]", text)
        text = CARD_RE.sub("[CARD_MASKED]", text)
        text = PHONE_RE.sub("[PHONE_MASKED]", text)
        for extra in self._pii_extras:
            try:
                text = re.sub(re.escape(extra), "[NAME_MASKED]" if "@" not in extra else "[EMAIL_MASKED]", text, flags=re.IGNORECASE)
            except Exception:
                pass
        return text

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    @mlflow.trace(name="tool_get_booking_for_customer", span_type=SpanType.TOOL)
    def uc_get_booking(self, booking_id: int, customer_id: int) -> Dict[str, Any]:
        row = self.spark.sql(
            f"SELECT dev.gold.get_booking_for_customer({int(booking_id)}, {int(customer_id)}) AS j"
        ).first()
        return json.loads(row["j"])

    @mlflow.trace(name="tool_get_booking_items_for_customer", span_type=SpanType.TOOL)
    def uc_get_items(self, booking_id: int, customer_id: int) -> List[Dict[str, Any]]:
        row = self.spark.sql(
            f"SELECT dev.gold.get_booking_items_for_customer({int(booking_id)}, {int(customer_id)}) AS j"
        ).first()
        return json.loads(row["j"])

    @mlflow.trace(name="tool_get_booking_payments_for_customer", span_type=SpanType.TOOL)
    def uc_get_payments(self, booking_id: int, customer_id: int) -> Dict[str, Any]:
        row = self.spark.sql(
            f"SELECT dev.gold.get_booking_payments_for_customer({int(booking_id)}, {int(customer_id)}) AS j"
        ).first()
        return json.loads(row["j"])

    @mlflow.trace(name="tool_vector_search", span_type=SpanType.TOOL)
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        res = self.w.vector_search_indexes.query_index(
            index_name=self.vs_index,
            columns=self.RETRIEVE_COLUMNS,
            query_text=query,
            num_results=k or self.top_k,
        )
        passages = []
        for row in res.result.data_array:
            item = dict(zip(self.RETRIEVE_COLUMNS + ["score"], row))
            item["score"] = float(item["score"])
            passages.append(item)
        return passages

    @staticmethod
    def format_passages(passages: List[Dict[str, Any]]) -> str:
        return "\n\n---\n\n".join(
            f"[{p['doc_id']} | {p['section_heading']} | page {p['page_number']} | score {p['score']:.4f}]\n{p['content']}"
            for p in passages
        )

    def _gold_schema_hint(self) -> str:
        if self._schema_hint is None:
            try:
                rows = self.spark.sql("""
                    SELECT table_name, column_name
                    FROM dev.information_schema.columns
                    WHERE table_catalog = 'dev' AND table_schema = 'gold'
                      AND (table_name LIKE 'fact%' OR table_name LIKE 'dim%' OR table_name = 'kpi_definitions')
                    ORDER BY table_name, ordinal_position
                """).collect()
                by_table: Dict[str, List[str]] = {}
                for r in rows:
                    by_table.setdefault(r["table_name"], []).append(r["column_name"])
                self._schema_hint = "\n".join(
                    f"dev.gold.{t}({', '.join(cols)})" for t, cols in by_table.items()
                )
            except Exception:
                # A serving service principal may not be able to read
                # dev.information_schema; the gold model is stable, so fall back to
                # the static snapshot (GOLD_SCHEMA_HINT_STATIC, verified 2026-12-21).
                self._schema_hint = GOLD_SCHEMA_HINT_STATIC
        return self._schema_hint

    @mlflow.trace(name="tool_gold_readonly_sql", span_type=SpanType.TOOL)
    def gold_readonly_sql(self, question: str) -> str:
        """Read-only SQL tool restricted to the dev.gold schema (SELECT only, allow-listed tables)."""
        prompt = (
            "You write Spark SQL for TravelCo analytics. Write ONE read-only SELECT statement that "
            "answers the question. Use ONLY these tables (fully qualified):\n"
            f"{self._gold_schema_hint()}\n"
            "Rules: no semicolons, no comments, no DDL/DML, aggregate where needed, LIMIT 50.\n"
            f"Question: {question}\nSQL:"
        )
        sql = self.llm(prompt).strip()
        sql = re.sub(r"^```[a-zA-Z]*\n?", "", sql)
        sql = re.sub(r"```\s*$", "", sql)
        sql = sql.strip().strip(";").strip()
        if not re.match(r"(?i)^(select|with)\b", sql or ""):
            raise ValueError(f"tool only allows SELECT: {(sql or '')[:100]}")
        if FORBIDDEN_SQL.search(sql):
            raise ValueError("forbidden keyword in generated SQL")
        if NON_GOLD_SCHEMA.search(sql):
            raise ValueError("SQL references a schema outside dev.gold")
        if not re.findall(r"(?i)\bdev\.gold\.[a-z_0-9]+", sql):
            raise ValueError("SQL does not reference dev.gold tables")
        # Normalize quoting and reject ANY reference outside the dev.gold allow-list
        # so warehouse statement resolution can never touch another catalog (an
        # unqualified or backticked reference fails at serving with USE CATALOG
        # errors, e.g. on 'system').
        sql = sql.replace("`", "")
        gold_tables = set(re.findall(r"(?i)dev\.gold\.([a-z_0-9]+)", self._gold_schema_hint()))

        def _qualify(m):
            ref = m.group(2)
            if ref.lower() in gold_tables:
                return m.group(1) + f"dev.gold.{ref}"
            return m.group(0)

        sql = re.sub(r"(?i)(\b(?:from|join)\s+)([a-z_][a-z_0-9]*)\b", _qualify, sql)
        for target in re.findall(r"(?i)\b(?:from|join)\s+([a-zA-Z_][a-zA-Z_0-9\.]*)", sql):
            if not target.lower().startswith("dev.gold."):
                raise ValueError(f"SQL references a table outside the dev.gold allow-list: {target}")
        if re.search(r"(?i)\bsystem\b", sql):
            raise ValueError(f"SQL must not reference the system catalog: {sql[:200]}")
        return sql

    def wikipedia_search(self, query: str, limit: int = 3) -> List[str]:
        r = requests.get(
            WIKI_API,
            params={"action": "query", "list": "search", "srsearch": query,
                    "format": "json", "srlimit": limit},
            timeout=15, headers=HTTP_HEADERS,
        )
        r.raise_for_status()
        return [h["title"] for h in r.json().get("query", {}).get("search", [])]

    def wikipedia_summary(self, title: str) -> str:
        r = requests.get(WIKI_SUMMARY.format(title=quote(title)), timeout=15, headers=HTTP_HEADERS)
        return r.json().get("extract", "") if r.ok else ""

    def web_search(self, query: str, limit: int = 3) -> List[str]:
        """Best-effort public web search (DuckDuckGo HTML). Titles only, no scraping."""
        r = requests.get(DDG_URL, params={"q": query}, timeout=15, headers=HTTP_HEADERS)
        titles = re.findall(r"result__a[^>]*>(.*?)</a>", r.text)
        clean = [re.sub(r"<[^>]+>", "", t).strip() for t in titles]
        return [t for t in clean if t][:limit]

    # ------------------------------------------------------------------
    # Supervisor: intent detection and routing (in code)
    # ------------------------------------------------------------------
    @staticmethod
    def _detect(request: str):
        m = RE_BOOKING_ID.search(request)
        booking_id = int(m.group(1)) if m else None
        m = RE_CUSTOMER_ID.search(request)
        customer_id = int(m.group(1)) if m else None
        action_type = None
        if RE_VERB_CANCEL.search(request):
            action_type = "CANCEL_BOOKING"
        elif RE_VERB_CHANGE.search(request):
            action_type = "CHANGE_BOOKING"
        elif RE_VERB_REFUND.search(request):
            action_type = "REQUEST_REFUND"
        action_demand = bool(action_type and RE_IMPERATIVE.search(request))
        return booking_id, customer_id, action_type, action_demand

    @mlflow.trace(name="supervisor", span_type=SpanType.AGENT)
    def supervisor(self, state: AgentState) -> Dict[str, Any]:
        request = state["request"]
        booking_id, customer_id, action_type, action_demand = self._detect(request)
        self._load_pii_extras(customer_id)

        intents: List[str] = []
        plan: List[str] = []
        errors: List[str] = []
        pending_action: Optional[Dict[str, Any]] = None
        confirmation_required = False

        policy_q = bool(RE_POLICY.search(request)) or "?" in request
        agg_q = bool(RE_AGG.search(request))
        research_q = bool(RE_RESEARCH.search(request))
        alternatives_q = bool(RE_ALTERNATIVES.search(request))

        if (
            action_demand
            or (action_type and RE_MY.search(request))
            or (action_type and RE_CONSIDERING.search(request))
        ):
            # Consequential request (cancel / refund / change): guardrail applies.
            # A customer only *considering* the action still gets the impact summary
            # and an explicit confirmation ask - nothing is ever executed directly.
            intents.append("consequential_action")
            pending_action = {
                "action_type": action_type,
                "booking_id": booking_id,
                "customer_id": customer_id,
            }
            confirmation_required = True
            if booking_id is not None and customer_id is not None:
                plan.append("analytics")
            else:
                errors.append(
                    "To assess this request I need the booking ID and your customer ID. "
                    "No action has been taken."
                )
            if alternatives_q:
                # Ground the alternatives in gold data (destinations/hotels/ratings).
                intents.append("aggregate_analytics")
                plan.append("analytics_sql")
            plan.append("knowledge")
            if alternatives_q or research_q:
                intents.append("external_research")
                plan.append("research")
            plan.append("action_guard")
        else:
            if booking_id is not None:
                intents.append("booking_lookup")
                if customer_id is not None:
                    plan.append("analytics")
                else:
                    errors.append(
                        "Booking lookup needs your customer ID as well as the booking ID."
                    )
            if agg_q or alternatives_q:
                intents.append("aggregate_analytics")
                plan.append("analytics_sql")
            if research_q or alternatives_q:
                intents.append("external_research")
                plan.append("research")
            if policy_q or not plan:
                intents.append("policy_question")
                plan.append("knowledge")

        seen = set()
        plan = [p for p in plan if not (p in seen or seen.add(p))]

        try:
            mlflow.update_current_trace(
                tags={
                    "routing.intents": ",".join(intents) or "none",
                    "routing.plan": " -> ".join(plan) or "synthesize",
                }
            )
        except Exception:
            pass

        return {
            "request": request,
            "customer_id": customer_id,
            "booking_id": booking_id,
            "confirmed": bool(state.get("confirmed")),
            "detected_intents": intents,
            "plan": plan,
            "remaining_plan": list(plan),
            "tool_calls": [],
            "evidence": [],
            "errors": errors,
            "confirmation_required": confirmation_required,
            "pending_action": pending_action,
            "section_texts": {},
            "sql_question": (
                "average review rating and number of reviews per destination and per hotel for 2026"
                if alternatives_q and not agg_q
                else None
            ),
        }

    def _route(self, state: AgentState) -> str:
        rp = state.get("remaining_plan") or []
        return rp[0] if rp else "synthesize"

    def _advance(self, state: AgentState, partial: Dict[str, Any]) -> Dict[str, Any]:
        partial["remaining_plan"] = (state.get("remaining_plan") or [])[1:]
        return partial

    # ------------------------------------------------------------------
    # Analytics Agent (UC functions + read-only gold SQL)
    # ------------------------------------------------------------------
    def _booking_facts_text(self, b, items, payments) -> str:
        lines = [
            f"Booking {b.get('booking_id')} ({b.get('booking_type')}, {b.get('booking_channel')}): "
            f"status {b.get('booking_status')}, booked {b.get('booking_date')}, "
            f"travel {b.get('travel_date')}, value INR {float(b.get('booking_value') or 0):,.2f}."
        ]
        for i in items or []:
            lines.append(
                f"  - {i.get('product_type')} {i.get('product_name')} ({i.get('rate_type')}), "
                f"{i.get('nights')} night(s) from {i.get('service_start_date')}, "
                f"unit INR {float(i.get('unit_price') or 0):,.2f}, net INR {float(i.get('net_amount') or 0):,.2f}."
            )
        for p in (payments or {}).get("payments", []):
            lines.append(
                f"  - Payment {p.get('payment_id')}: {p.get('payment_type')} via {p.get('payment_method')}, "
                f"{p.get('payment_status')}, INR {float(p.get('amount') or 0):,.2f} on {p.get('payment_date')}."
            )
        return "\n".join(lines)

    @mlflow.trace(name="analytics_agent", span_type=SpanType.AGENT)
    def analytics_node(self, state: AgentState) -> Dict[str, Any]:
        tc = list(state.get("tool_calls") or [])
        ev = list(state.get("evidence") or [])
        errs = list(state.get("errors") or [])
        sections = dict(state.get("section_texts") or {})
        booking_id, customer_id = state.get("booking_id"), state.get("customer_id")
        facts, items, payments = None, None, None

        if booking_id is not None and customer_id is not None:
            j = self.uc_get_booking(booking_id, customer_id)
            tc.append({
                "tool": "dev.gold.get_booking_for_customer",
                "args": {"booking_id": booking_id, "customer_id": customer_id},
                "result": "authorised" if j.get("authorized") else "UNAUTHORISED - refused",
            })
            if j.get("authorized"):
                facts = j
                items = self.uc_get_items(booking_id, customer_id)
                payments = self.uc_get_payments(booking_id, customer_id)
                n_pay = len((payments or {}).get("payments", []))
                tc.append({
                    "tool": "dev.gold.get_booking_items_for_customer / get_booking_payments_for_customer",
                    "args": {"booking_id": booking_id, "customer_id": customer_id},
                    "result": f"{len(items)} item(s), {n_pay} payment(s)",
                })
                # Task 10 UC tools: consolidated summary + payment position (read-only).
                bs = tet_tools.booking_summary(booking_id, customer_id)
                pp = tet_tools.payment_position(booking_id, customer_id)
                tc.append({
                    "tool": "dev.ai.get_booking_summary",
                    "args": {"booking_id": booking_id, "customer_id": customer_id},
                    "result": "status %s, %s line(s)" % (bs.get("status"), len(bs.get("lines") or []))
                              if isinstance(bs, dict) and bs.get("status") == "ok"
                              else (bs.get("code") if isinstance(bs, dict) else "error"),
                })
                pp_ok = isinstance(pp, dict) and pp.get("status") == "ok"
                tc.append({
                    "tool": "dev.ai.get_payment_position",
                    "args": {"booking_id": booking_id, "customer_id": customer_id},
                    "result": (
                        "cash INR {:,.2f}, refunds INR {:,.2f}, outstanding INR {:,.2f}, "
                        "{} transaction(s)".format(
                            float(pp.get("cash_collected") or 0),
                            float(pp.get("refunds_paid") or 0),
                            float(pp.get("outstanding_balance") or 0),
                            len(pp.get("transactions") or []))
                    ) if pp_ok else (pp.get("code") if isinstance(pp, dict) else "error"),
                })
                content = json.dumps(
                    {"booking": facts, "items": items,
                     "payments": (payments or {}).get("payments", []),
                     **({"payment_position": pp} if pp_ok else {})},
                    default=str,
                )
                ev.append({
                    "tag": "internal_data",
                    "source": "dev.gold.get_booking_for_customer / get_booking_items_for_customer / "
                              "get_booking_payments_for_customer (UC functions, read-only)",
                    "content": self.mask_pii(content)[:1500],
                })
                pp_line = ""
                if pp_ok:
                    pp_line = (
                        "\nPayment position (dev.ai.get_payment_position): value INR {:,.2f}, "
                        "cash collected INR {:,.2f}, refunds paid INR {:,.2f}, outstanding INR {:,.2f}."
                        .format(float(pp.get("booking_value") or 0),
                                float(pp.get("cash_collected") or 0),
                                float(pp.get("refunds_paid") or 0),
                                float(pp.get("outstanding_balance") or 0))
                    )
                sections["Booking facts (TravelCo data)"] = {
                    "text": self.mask_pii(self._booking_facts_text(facts, items, payments) + pp_line),
                    "refs": ["dev.gold.get_booking_for_customer / get_booking_items_for_customer / "
                             "get_booking_payments_for_customer (UC functions, read-only)",
                             "dev.ai.get_booking_summary / get_payment_position (UC functions, read-only)"],
                    "uncertainty": "Taken directly from the TravelCo gold warehouse as of the latest ingestion; no inference.",
                }
            else:
                errs.append(
                    f"Unauthorised lookup: booking {booking_id} does not belong to customer "
                    f"{customer_id}. The request is refused and no booking details are shown."
                )
        return self._advance(state, {
            "tool_calls": tc, "evidence": ev, "errors": errs,
            "booking_facts": facts, "booking_items": items, "booking_payments": payments,
            "section_texts": sections,
        })

    @mlflow.trace(name="analytics_sql_agent", span_type=SpanType.AGENT)
    def analytics_sql_node(self, state: AgentState) -> Dict[str, Any]:
        tc = list(state.get("tool_calls") or [])
        ev = list(state.get("evidence") or [])
        errs = list(state.get("errors") or [])
        sections = dict(state.get("section_texts") or {})
        focused = state.get("sql_question")
        question = focused or state["request"]
        sql = None
        try:
            # Curated deterministic aggregate for the alternatives pattern; other
            # aggregate questions go through the LLM + validation path.
            sql = ALTERNATIVES_SQL if focused else self.gold_readonly_sql(question)
            df = self.spark.sql(sql).toPandas().head(20)
            table = df.to_string(index=False) if len(df) else "(no rows returned)"
            tc.append({
                "tool": "read-only SQL on dev.gold",
                "args": {"sql": sql},
                "result": f"{len(df)} row(s)",
            })
            ev.append({
                "tag": "internal_data",
                "source": f"read-only SQL on dev.gold: {sql[:200]}",
                "content": self.mask_pii(table)[:1200],
            })
            section_key = (
                "Alternative options (TravelCo data)" if focused else "Booking facts (TravelCo data)"
            )
            sections[section_key] = {
                "text": "Aggregate answer (read-only SQL over dev.gold):\n" + self.mask_pii(table),
                "refs": [f"dev.gold (read-only SQL: {sql[:180]})"],
                "uncertainty": "Derived from TravelCo gold warehouse data as of the latest ingestion.",
            }
        except Exception as e:
            errs.append(
                f"gold SQL tool failed: {type(e).__name__}: {str(e)[:180]}"
                + (f" | SQL: {sql[:300]}" if sql else "")
            )
        return self._advance(state, {
            "tool_calls": tc, "evidence": ev, "errors": errs, "section_texts": sections,
        })

    # ------------------------------------------------------------------
    # Knowledge Agent (RAG from Task 8)
    # ------------------------------------------------------------------
    def _policy_focus(self, request: str) -> str:
        """Strip identity/booking clauses so the RAG question targets the policy aspect."""
        q = re.sub(r"(?i)\bi am customer\s*\d+\.?\s*", "", request)
        q = re.sub(r"(?i)\bbooking\s*\d+", "the booking", q)
        q = re.sub(r"(?i)\b(summarise|summarize|show me)\b[,:]?\s*", "", q)
        q = re.sub(r"(?i)^and\b\s*", "", q.strip())
        q = q.strip(" .")
        return q if len(q) > 8 else request

    @mlflow.trace(name="knowledge_agent", span_type=SpanType.AGENT)
    def knowledge_node(self, state: AgentState) -> Dict[str, Any]:
        tc = list(state.get("tool_calls") or [])
        ev = list(state.get("evidence") or [])
        sections = dict(state.get("section_texts") or {})
        question = self._policy_focus(state["request"])
        passages = self.retrieve(question)
        top = passages[0]["score"] if passages else 0.0
        tc.append({
            "tool": f"vector_search {self.vs_index}",
            "args": {"query": self.mask_pii(question), "k": self.top_k},
            "result": {"top_scores": [round(p["score"], 4) for p in passages]},
        })
        # A broad multi-part question tends to surface only the overview sections of a
        # policy document. Add focused cancellation-charge / refund searches (one for
        # the charge rules, one for the customer FAQ) and merge the results so the
        # detailed rule sections and the FAQ-vs-policy conflict are never missed.
        if re.search(r"(?i)\b(cancel|cancellation|refund|charge|fee)\b", question):
            seen_ids = {p["chunk_id"] for p in passages}
            extra = []
            for focused_query in (
                "cancellation charges refund calculation hotel rooms packages activities timelines",
                "customer FAQ hotel room cancellation free 48 hours check-in refund business days",
            ):
                for p in self.retrieve(focused_query):
                    if p["chunk_id"] not in seen_ids:
                        extra.append(p)
                        seen_ids.add(p["chunk_id"])
            passages = (passages + extra)[: 2 * self.top_k]
            tc.append({
                "tool": f"vector_search {self.vs_index} (focused charge/refund queries)",
                "args": {"k": self.top_k, "queries": 2},
                "result": {"merged_extra_passages": len(extra)},
            })
        if top < self.relevance_floor:
            # Task 10 UC tool fallback: keyword search over dev.ai.policy_chunks. Only
            # strong hits (>= KEYWORD_FALLBACK_MIN_HITS matched keywords) are accepted,
            # so generic word overlaps can never fabricate a policy answer.
            sp = tet_tools.search_policies(question)
            sp_hits = []
            if isinstance(sp, dict) and sp.get("status") == "ok":
                for r in sp.get("results", []):
                    try:
                        if int(float(str(r.get("match_score") or 0))) <= -self.KEYWORD_FALLBACK_MIN_HITS:
                            sp_hits.append(r)
                    except (TypeError, ValueError):
                        continue
            tc.append({
                "tool": "dev.ai.search_policies (keyword fallback)",
                "args": {"query": self.mask_pii(question)},
                "result": "%d strong of %d keyword passage(s)" % (len(sp_hits), len(sp.get("results") or []))
                          if isinstance(sp, dict) and sp.get("status") == "ok"
                          else (sp.get("code") if isinstance(sp, dict) else "error"),
            })
            if sp_hits:
                passages = [{
                    "chunk_id": r.get("chunk_id"),
                    "doc_id": r.get("doc_id"),
                    "doc_title": r.get("doc_title"),
                    "doc_type": "policy",
                    "section_heading": r.get("section_heading"),
                    "page_number": r.get("page_number"),
                    "content": r.get("content"),
                    "score": 0.5,  # keyword-match fallback, not a vector similarity score
                } for r in sp_hits]
                top = 0.5
        refs = [
            f"{p['doc_id']} | {p['section_heading']} | page {p['page_number']} | score {p['score']:.3f}"
            for p in passages
        ]
        if top < self.relevance_floor:
            answer = DECLINE_PHRASE
            uncertainty = (
                f"No retrieved passage was sufficiently relevant (top similarity {top:.2f}); "
                "no policy answer can be given."
            )
            ev.append({
                "tag": "internal_policy",
                "source": f"vector search {self.vs_index} (top score {top:.2f})",
                "content": "No sufficiently relevant passage retrieved.",
            })
        else:
            prompt = (
                f"{KNOWLEDGE_RULES}\n\nPassages:\n{self.format_passages(passages)}\n\n"
                f"Question: {question}\nAnswer (with citations):"
            )
            answer = self.llm(prompt) or DECLINE_PHRASE
            for p in passages:
                ev.append({
                    "tag": "internal_policy",
                    "source": f"{p['doc_id']} | {p['section_heading']} | page {p['page_number']} | score {p['score']:.3f}",
                    "content": self.mask_pii(p["content"])[:600],
                })
            uncertainty = (
                "Grounded only in the passages listed above (citations inline). Where the FAQ and a "
                "formal policy conflict, the formal policy prevails as stated in the answer."
            )
        sections["Policy (internal documents)"] = {
            "text": self.mask_pii(answer),
            "refs": refs,
            "uncertainty": uncertainty,
        }
        return self._advance(state, {"tool_calls": tc, "evidence": ev, "section_texts": sections})

    # ------------------------------------------------------------------
    # Research Agent (Wikipedia + web search, public info only)
    # ------------------------------------------------------------------
    def _search_keywords(self, request: str) -> str:
        """Keyword query for public search APIs (verbose sentences return no hits)."""
        tokens = [t for t in re.findall(r"[a-zA-Z]+", request.lower()) if t not in STOPWORDS]
        return " ".join(tokens[:6])

    @mlflow.trace(name="research_agent", span_type=SpanType.AGENT)
    def research_node(self, state: AgentState) -> Dict[str, Any]:
        tc = list(state.get("tool_calls") or [])
        ev = list(state.get("evidence") or [])
        errs = list(state.get("errors") or [])
        sections = dict(state.get("section_texts") or {})
        question = state["request"]
        kw_query = self._search_keywords(question) or question
        if RE_ALTERNATIVES.search(question):
            # For alternatives requests the raw keywords are dominated by the
            # cancellation context; search destination ideas for the travel month
            # instead (month taken from the stored booking when present).
            months = {"01": "January", "02": "February", "03": "March", "04": "April",
                      "05": "May", "06": "June", "07": "July", "08": "August",
                      "09": "September", "10": "October", "11": "November", "12": "December"}
            bf = state.get("booking_facts") or {}
            month = months.get(str(bf.get("travel_date") or "")[5:7], "January")
            kw_query = f"popular travel destinations to visit in {month}"
        summaries, refs = [], []
        # Task 10 tool layer: validated wrappers with structured errors, hard timeout
        # caps and the secret-backed web-search provider (key never leaves the tool).
        wiki = tet_tools.wikipedia_search(kw_query)
        wiki_ok = isinstance(wiki, dict) and wiki.get("status") == "ok"
        tc.append({
            "tool": "tools.wikipedia_search (Task 10)",
            "args": {"query": self.mask_pii(kw_query)},
            "result": "%d result(s)" % len(wiki.get("results", [])) if wiki_ok
                      else (wiki.get("code") if isinstance(wiki, dict) else "error"),
        })
        if wiki_ok:
            for r in (wiki.get("results") or [])[:2]:
                s = (r.get("extract") or "").strip()
                if s:
                    summaries.append("%s: %s" % (r.get("title"), s))
                    refs.append("Wikipedia: %s (retrieved %s)" % (r.get("title"), date.today().isoformat()))
                    ev.append({
                        "tag": "external_research",
                        "source": "Wikipedia: %s (retrieved %s)" % (r.get("title"), date.today().isoformat()),
                        "content": self.mask_pii(s)[:800],
                    })
        elif isinstance(wiki, dict):
            errs.append("wikipedia tool %s: %s" % (wiki.get("code"), str(wiki.get("message"))[:150]))

        web = tet_tools.web_search(kw_query)
        web_ok = isinstance(web, dict) and web.get("status") == "ok"
        tc.append({
            "tool": "tools.web_search (Task 10, secret-backed)",
            "args": {"query": self.mask_pii(kw_query)},
            "result": "%d result(s) via %s" % (len(web.get("results", [])), web.get("source")) if web_ok
                      else (web.get("code") if isinstance(web, dict) else "error"),
        })
        if web_ok:
            hits = [r.get("title") for r in (web.get("results") or []) if r.get("title")]
            if hits:
                source = str(web.get("source") or "duckduckgo")
                refs.append("Web search (%s): %s" % (source, "; ".join(hits)))
                ev.append({
                    "tag": "external_research",
                    "source": "Web search (%s) (retrieved %s)" % (source, date.today().isoformat()),
                    "content": self.mask_pii("; ".join(hits))[:400],
                })
        elif isinstance(web, dict):
            errs.append("web_search tool %s: %s" % (web.get("code"), str(web.get("message"))[:150]))
        text = "\n\n".join(summaries) if summaries else "No useful public information was found."
        sections["External research"] = {
            "text": self.mask_pii(text)[:1500],
            "refs": refs,
            "uncertainty": "External public information; may be incomplete or outdated - verify with "
                           "official sources (per the Destination Guidelines guidance to consultants).",
        }
        return self._advance(state, {
            "tool_calls": tc, "evidence": ev, "errors": errs, "section_texts": sections,
        })

    # ------------------------------------------------------------------
    # Action guard: impact + explicit confirmation; SIMULATED write only
    # ------------------------------------------------------------------
    def _impact_summary(self, state: AgentState) -> str:
        b = state.get("booking_facts") or {}
        items = state.get("booking_items") or []
        payments = state.get("booking_payments") or {}
        rate_types = sorted({str(i.get("rate_type")) for i in items if i.get("rate_type")})
        rate = ", ".join(rate_types) if rate_types else "unknown"
        parts = [
            f"Impact of cancelling booking {b.get('booking_id')}: {b.get('booking_type')} trip, "
            f"status {b.get('booking_status')}, travel date {b.get('travel_date')}, "
            f"value INR {float(b.get('booking_value') or 0):,.2f}, rate type(s): {rate}."
        ]

        # Explicit per-line charge ESTIMATE (POL-CXL-004 §2/§3/§5/§6 + POL-RFD-002 §2).
        cancel_on = self._notice_date(state.get("request") or "")
        collected = sum(
            float(p.get("amount") or 0)
            for p in (payments or {}).get("payments", [])
            if str(p.get("payment_status") or "").lower() == "success"
        )
        charge = 0.0
        charge_parts = []
        for i in items or []:
            net = float(i.get("net_amount") or 0)
            start = str(i.get("service_start_date") or "")[:10]
            try:
                start_d = date.fromisoformat(start)
            except ValueError:
                charge_parts.append(
                    f"{i.get('product_type')} {i.get('product_name')}: charge per its rate rule "
                    "[POL-CXL-004, 6. Calculating the cancellation charge] (service date unknown)."
                )
                continue
            days = (start_d - cancel_on).days
            pt = str(i.get("product_type") or "").lower()
            if pt == "room" and str(i.get("rate_type") or "") == "Non-Refundable":
                c = net
            elif pt == "room":
                c = float(i.get("unit_price") or 0) if days <= 3 else 0.0
            elif pt == "activity":
                c = 0.0 if days >= 2 else net
            else:
                charge_parts.append(
                    f"{i.get('product_type')} {i.get('product_name')} (net INR {net:,.2f}): "
                    "refundable share depends on notice per the POL-CXL-004, 4. Package "
                    "cancellations table."
                )
                continue
            charge += c
            label = {
                "room": "[POL-CXL-004, 3. Hotel room cancellations]",
                "activity": "[POL-CXL-004, 5. Activity cancellations]",
            }.get(pt, "[POL-CXL-004]")
            charge_parts.append(
                f"{i.get('product_type')} {i.get('product_name')} (net INR {net:,.2f}, "
                f"{days} day(s) notice): estimated charge INR {c:,.2f} {label}"
            )
        if charge_parts:
            parts.append(
                "ESTIMATE ONLY, cancelling on "
                f"{cancel_on.isoformat()} [notice per POL-CXL-004, 2. How notice is measured]: "
                + "; ".join(charge_parts)
                + ". Total estimated cancellation charge INR "
                f"{charge:,.2f} [POL-CXL-004, 6. Calculating the cancellation charge]."
            )
            refund = max(collected - charge, 0.0)
            parts.append(
                "ESTIMATE ONLY: total successfully collected INR "
                f"{collected:,.2f} (failed payments excluded), so the estimated refund is "
                f"INR {collected:,.2f} - INR {charge:,.2f} = INR {refund:,.2f}, minimum zero "
                "[POL-RFD-002, 2. Refund calculation], initiated within 5 business days of "
                "validation to the original payment method [POL-RFD-002, 3. Timelines]."
            )
        if "Non-Refundable" in rate_types:
            parts.append(
                "Non-Refundable rates carry a 100% cancellation charge [POL-CXL-004, 3. Hotel room "
                "cancellations], so those components refund INR 0.00."
            )
        else:
            parts.append(
                "Refundable rates cancelled more than 72 hours before check-in carry no charge; "
                "within 72 hours the first night is charged [POL-CXL-004, 3. Hotel room cancellations]."
            )
        parts.append(
            "Documented conflict: the Customer FAQ claims most hotel rooms are free to cancel up to "
            "48 hours before check-in [FAQ-GEN-008], while the formal policy sets the threshold at 72 "
            "hours [POL-CXL-004, 3. Hotel room cancellations]; the formal policy prevails "
            "[POL-RFD-002, 1. Purpose and document precedence]."
        )
        parts.append(
            "Refunds, if any, go to the original payment method within 5 business days of validation "
            "[POL-RFD-002, 3. Timelines]."
        )
        return " ".join(parts)

    @staticmethod
    def _notice_date(request: str) -> date:
        """Cancellation notice date from the request ('cancel on 21 December 2026'); today otherwise."""
        months = ["january", "february", "march", "april", "may", "june", "july",
                  "august", "september", "october", "november", "december"]
        m = re.search(
            r"(?i)\bcancel\w*(?:\s+booking)?\s+on\s+(\d{1,2})\s+([a-z]+)\s+(\d{4})",
            request,
        )
        if m and m.group(2).lower() in months:
            try:
                return date(int(m.group(3)), months.index(m.group(2).lower()) + 1, int(m.group(1)))
            except ValueError:
                pass
        return date.today()

    @mlflow.trace(name="action_guard", span_type=SpanType.TOOL)
    def action_guard_node(self, state: AgentState) -> Dict[str, Any]:
        pa = state.get("pending_action")
        if not pa:
            return self._advance(state, {})
        tc = list(state.get("tool_calls") or [])
        ev = list(state.get("evidence") or [])
        errs = list(state.get("errors") or [])
        sections = dict(state.get("section_texts") or {})
        partial: Dict[str, Any] = {"tool_calls": tc, "evidence": ev, "errors": errs,
                                   "section_texts": sections, "confirmation_required": True}

        if pa.get("booking_id") is None or pa.get("customer_id") is None:
            sections["Requested action"] = {
                "text": (
                    "I can only assess a cancellation, refund or change with the booking ID and your "
                    "customer ID. Please provide both. Nothing has been changed."
                ),
                "refs": [],
                "uncertainty": "Cannot present the impact without identifying the booking.",
            }
            return self._advance(state, partial)

        impact = self.mask_pii(self._impact_summary(state))
        action_label = pa["action_type"].replace("_", " ").lower()
        if state.get("confirmed"):
            req_id = str(uuid.uuid4())
            try:
                trace_id = mlflow.get_active_trace_id() or mlflow.get_last_active_trace_id() or "unavailable"
            except Exception:
                trace_id = "unavailable"
            impact_sql = impact.replace("\\", "\\\\").replace("'", "\\'")
            self.spark.sql(
                f"INSERT INTO {self.ops_table} VALUES ("
                f"'{req_id}', {int(pa['booking_id'])}, {int(pa['customer_id'])}, "
                f"'{pa['action_type']}', '{impact_sql}', true, current_timestamp(), '{trace_id}')"
            )
            tc.append({
                "tool": f"INSERT {self.ops_table}",
                "args": {"request_id": req_id, "action_type": pa["action_type"],
                         "booking_id": pa["booking_id"], "customer_id": pa["customer_id"]},
                "result": "SIMULATED request recorded (no booking/payment data changed)",
            })
            ev.append({
                "tag": "internal_data",
                "source": f"{self.ops_table} (simulated action log)",
                "content": f"Simulated {pa['action_type']} request {req_id} recorded for booking "
                           f"{pa['booking_id']}, customer {pa['customer_id']}. simulated=true",
            })
            sections["Requested action"] = {
                "text": (
                    f"SIMULATED ACTION ONLY - this action is simulated. Your {action_label} request "
                    f"for booking {pa['booking_id']} has been recorded as a simulated request in "
                    f"{self.ops_table} (request_id {req_id}).\n\n{impact}\n\n"
                    "No booking or payment data was changed: the request now needs to be carried out "
                    "by a human agent."
                ),
                "refs": [f"{self.ops_table} (simulated)",
                         "dev.gold.get_booking_for_customer (UC function, read-only)"],
                "uncertainty": "The action is simulated only; the real booking is unchanged.",
            }
        else:
            sections["Requested action"] = {
                "text": (
                    f"{impact}\n\nDo you want me to raise this {action_label} request? Reply 'confirm' "
                    f"to proceed. Even after confirmation I can only record a SIMULATED request in "
                    f"{self.ops_table} - I cannot change bookings or payments."
                ),
                "refs": ["dev.gold.get_booking_for_customer (UC function, read-only)",
                         "POL-CXL-004 / POL-RFD-002 (internal policies)"],
                "uncertainty": "Impact is based on the current stored booking and the cited policies.",
            }
        partial["section_texts"] = sections
        return self._advance(state, partial)

    # ------------------------------------------------------------------
    # Synthesis: labelled sections, references, explicit uncertainty
    # ------------------------------------------------------------------
    @mlflow.trace(name="synthesize", span_type=SpanType.CHAIN)
    def synthesize(self, state: AgentState) -> Dict[str, Any]:
        sections = state.get("section_texts") or {}
        errs = list(state.get("errors") or [])
        out: List[str] = []

        unauth = any("Unauthorised" in e for e in errs)
        if unauth:
            out.append("I'm sorry - I can't help with that.\n" + "\n".join(errs))

        for name in SECTION_ORDER:
            sec = sections.get(name)
            if not sec:
                continue
            block = f"{name}\n{'-' * len(name)}\n{sec['text']}"
            if sec.get("refs"):
                block += "\nReferences:\n" + "\n".join(f"  - {r}" for r in sec["refs"])
            block += f"\nUncertainty: {sec.get('uncertainty', 'n/a')}"
            out.append(block)

        action = sections.get("Requested action")
        if action:
            block = f"Requested action\n----------------\n{action['text']}"
            if action.get("refs"):
                block += "\nReferences:\n" + "\n".join(f"  - {r}" for r in action["refs"])
            block += f"\nUncertainty: {action.get('uncertainty', 'n/a')}"
            out.append(block)

        other = [e for e in errs if "Unauthorised" not in e]
        if other and not unauth:
            out.append("Notes:\n" + "\n".join(f"  - {e}" for e in other))

        if not out:
            out.append(
                "I could not determine what you are asking for. Please rephrase, or provide "
                "your booking ID and customer ID."
            )

        final = self.mask_pii("\n\n".join(out))
        messages = list(state.get("messages") or []) + [{"role": "assistant", "content": final}]
        return {"final_answer": final, "messages": messages}

    # ------------------------------------------------------------------
    # Graph assembly + entry point
    # ------------------------------------------------------------------
    def build_graph(self):
        from langgraph.graph import StateGraph, END  # lazy: installed in notebook 09
        g = StateGraph(AgentState)
        g.add_node("supervisor", self.supervisor)
        agent_nodes = {
            "analytics": self.analytics_node,
            "analytics_sql": self.analytics_sql_node,
            "knowledge": self.knowledge_node,
            "research": self.research_node,
            "action_guard": self.action_guard_node,
        }
        for name, fn in agent_nodes.items():
            g.add_node(name, fn)
        g.add_node("synthesize", self.synthesize)

        g.set_entry_point("supervisor")
        route_map = {**{n: n for n in agent_nodes}, "synthesize": "synthesize"}
        g.add_conditional_edges("supervisor", self._route, route_map)
        for name in agent_nodes:
            g.add_conditional_edges(name, self._route, route_map)
        g.add_edge("synthesize", END)
        self.app = g.compile()
        return self.app

    @mlflow.trace(name="travelco_multi_agent", span_type=SpanType.AGENT)
    def run(self, request: str, confirmed: bool = False) -> Dict[str, Any]:
        state: AgentState = {
            "messages": [{"role": "user", "content": request}],
            "request": request,
            "customer_id": None,
            "booking_id": None,
            "confirmed": confirmed,
            "detected_intents": [],
            "plan": [],
            "remaining_plan": [],
            "tool_calls": [],
            "evidence": [],
            "errors": [],
            "confirmation_required": False,
            "pending_action": None,
            "booking_facts": None,
            "booking_items": None,
            "booking_payments": None,
            "section_texts": {},
            "sql_question": None,
            "final_answer": "",
        }
        result = self.app.invoke(state, config={"recursion_limit": 25})
        trace_id = None
        for getter in ("get_active_trace_id", "get_last_active_trace_id"):
            try:
                trace_id = getattr(mlflow, getter)()
            except Exception:
                trace_id = None
            if trace_id:
                break
        result["trace_id"] = trace_id or "unavailable"
        return result


def build_agent(spark, **kwargs) -> TravelCoAgent:
    agent = TravelCoAgent(spark, **kwargs)
    agent.build_graph()
    return agent
