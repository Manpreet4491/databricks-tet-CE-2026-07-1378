"""Task 10 - Tool Calling and Integrations: read-only agent tools for TravelCo.

All tools return a JSON-serialisable dict. Invalid input NEVER raises: it returns a
structured error {"status": "error", "code": <CODE>, "message": <text>} so the agent
can handle it gracefully. Every outbound HTTP call uses a timeout <= 10 seconds and
handles unavailable services and timeouts as structured errors (web_search also falls
back to the keyless DuckDuckGo endpoint when the provider is unavailable).

Secrets: the web-search provider API key is read ONLY from the Databricks secret scope
`travel_tet` (key WEB_SEARCH_API_KEY). It is never printed, logged, embedded in prompts
or traces, committed to Git, or included in any returned payload or error message.
"""

import json
import re
import time

import requests

# Lazy SparkSession: created on first use so importing this module never requires a
# live Spark context (needed to log/serve the agent as an MLflow model, where the
# tool wrappers are loaded inside the serving container without Spark).
_spark_session = None


def _spark():
    global _spark_session
    if _spark_session is None:
        from pyspark.sql import SparkSession
        _spark_session = SparkSession.builder.getOrCreate()
    return _spark_session


def __getattr__(name):
    # Module-level `tools.spark` still resolves (PEP 562), created lazily on access.
    if name == "spark":
        return _spark()
    raise AttributeError("module 'tools' has no attribute %r" % name)

# ---------------------------------------------------------------- constants --

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
DDG_URL = "https://html.duckduckgo.com/html/"
WEB_SEARCH_TIMEOUT = 10          # seconds; hard cap for every outbound call
SEARCH_PROVIDER_URL = "https://api.search-provider.example/v1/search"
SECRET_SCOPE = "travel_tet"
SECRET_KEY = "WEB_SEARCH_API_KEY"
PLACEHOLDER_PREFIX = "PLACEHOLDER"
HTTP_HEADERS = {"User-Agent": "TravelCo-Agent/1.0 (Task10 tool integrations)"}


# ------------------------------------------------------------ helpers/errors --

def _err(code, message):
    """Structured error payload - the ONLY way tools report failures."""
    return {"status": "error", "code": code, "message": message}


def validate_query(query, max_len=300, min_len=3):
    """Validate a search query. Returns (clean_query, None) or (None, error_dict)."""
    if not isinstance(query, str):
        return None, _err("INVALID_ARGUMENT",
                          "query must be a string of %d to %d characters" % (min_len, max_len))
    q = query.strip()
    if len(q) < min_len or len(q) > max_len:
        return None, _err("INVALID_ARGUMENT",
                          "query must be a string of %d to %d characters" % (min_len, max_len))
    return q, None


def validate_positive_id(value, name):
    """Validate a positive integer ID. Returns (int_value, None) or (None, error_dict)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        return None, _err("INVALID_ARGUMENT", "%s must be a positive integer" % name)
    v = int(value)
    if v <= 0:
        return None, _err("INVALID_ARGUMENT", "%s must be a positive integer" % name)
    return v, None


def get_web_search_api_key():
    """Read the provider key from secret scope travel_tet. NEVER log or return it.

    Returns the secret string, or None when the scope/key is missing. A placeholder
    value (no real provider key exists in this sandbox) is signalled via has_real_key().
    """
    try:
        try:
            db = dbutils  # notebook-global when running as a notebook cell
        except NameError:
            from pyspark.dbutils import DBUtils
            db = DBUtils(_spark())  # module context: DBUtils facade directly
        return db.secrets.get(scope=SECRET_SCOPE, key=SECRET_KEY)
    except Exception:
        return None


def has_real_key():
    key = get_web_search_api_key()
    return bool(key) and not key.startswith(PLACEHOLDER_PREFIX)


def _http_get(url, timeout, params=None, headers=None):
    """GET with hard timeout; returns (response, None) or (None, structured error)."""
    t0 = time.time()
    try:
        resp = requests.get(url, params=params, headers=headers or HTTP_HEADERS,
                            timeout=max(0.05, min(float(timeout), WEB_SEARCH_TIMEOUT)))
        return resp, None
    except requests.exceptions.Timeout:
        return None, _err("TIMEOUT",
                          "the external service did not respond within %.1f seconds" % timeout)
    except requests.exceptions.ConnectionError:
        return None, _err("UNAVAILABLE",
                          "the external service is unreachable (connection error)")
    except requests.exceptions.RequestException as exc:
        return None, _err("UNAVAILABLE",
                          "the external service request failed: %s" % type(exc).__name__)
    finally:
        # never leak anything secret in timing; kept simple intentionally
        _ = time.time() - t0


# --------------------------------------------------------- UC tool wrappers --

def _uc_json(sql):
    try:
        row = _spark().sql(sql).collect()[0][0]
    except Exception as exc:
        return _err("UC_FUNCTION_ERROR", "Unity Catalog function call failed: %s"
                    % type(exc).__name__)
    try:
        return json.loads(row)
    except Exception:
        return _err("UC_FUNCTION_ERROR", "Unity Catalog function returned invalid JSON")


def booking_summary(booking_id, customer_id):
    """dev.ai.get_booking_summary - booking header + lines, only if the booking
    belongs to that customer. Never raises; returns structured errors."""
    bid, e = validate_positive_id(booking_id, "booking_id")
    if e:
        return e
    cid, e = validate_positive_id(customer_id, "customer_id")
    if e:
        return e
    return _uc_json("SELECT dev.ai.get_booking_summary(%d, %d) AS r" % (bid, cid))


def payment_position(booking_id, customer_id):
    """dev.ai.get_payment_position - value, Cash Collected, Refunds Paid, Outstanding
    Balance and the transaction list, only if the booking belongs to the customer."""
    bid, e = validate_positive_id(booking_id, "booking_id")
    if e:
        return e
    cid, e = validate_positive_id(customer_id, "customer_id")
    if e:
        return e
    return _uc_json("SELECT dev.ai.get_payment_position(%d, %d) AS r" % (bid, cid))


def search_policies(query):
    """dev.ai.search_policies - Task 8 retrieval registered as a UC tool: keyword
    search over the indexed policy chunks, top-3 passages with doc references."""
    q, e = validate_query(query)
    if e:
        return e
    safe = q.replace("'", "''")
    return _uc_json("SELECT dev.ai.search_policies('%s') AS r" % safe)


# --------------------------------------------------------- external research --

def wikipedia_search(query, timeout=WEB_SEARCH_TIMEOUT):
    """Search Wikipedia and return page titles/urls/extracts for the top matches."""
    q, e = validate_query(query)
    if e:
        return e
    resp, err = _http_get(WIKI_API, timeout, params={
        "action": "opensearch", "search": q, "limit": 3, "format": "json"})
    if err:
        return err
    if resp.status_code != 200:
        return _err("UNAVAILABLE", "Wikipedia returned HTTP %d" % resp.status_code)
    try:
        _q, titles, _desc, urls = resp.json()
    except Exception:
        return _err("UNAVAILABLE", "Wikipedia returned an unexpected payload")
    results = []
    for title, url in list(zip(titles, urls))[:3]:
        extract = ""
        sresp, serr = _http_get(WIKI_SUMMARY + requests.utils.quote(title, safe=""), timeout)
        if sresp is not None and sresp.status_code == 200:
            try:
                extract = (sresp.json().get("extract") or "")[:500]
            except Exception:
                extract = ""
        results.append({"title": title, "url": url, "extract": extract})
    return {"status": "ok", "results": results}


def _ddg_search(q, timeout, url=None):
    """Keyless DuckDuckGo HTML search. Returns result list or raises nothing
    (returns [] on parse problems - callers treat [] as no results)."""
    if url is None:
        url = DDG_URL
    resp, err = _http_get(url, timeout, params={"q": q})
    if err or resp.status_code != 200:
        return None, (err or _err("UNAVAILABLE", "web service returned HTTP %d" % resp.status_code))
    titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', resp.text, flags=re.S)
    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"', resp.text, flags=re.S)
    clean = [re.sub(r"<[^>]+>", "", t).strip() for t in titles]
    results = [{"title": t, "url": l} for t, l in list(zip(clean, links))[:5] if t]
    return results, None


def web_search(query, timeout=None):
    """Web search. The provider API key is read from secret scope travel_tet and sent
    ONLY as an HTTP header; it never appears in prompts, logs, traces or results.
    With the placeholder key (no real provider in this sandbox) it uses the keyless
    DuckDuckGo endpoint. Unavailable provider -> keyless fallback; total failure ->
    structured error; timeout (<= 10s) -> structured TIMEOUT error."""
    q, e = validate_query(query)
    if e:
        return e
    t = WEB_SEARCH_TIMEOUT if timeout is None else max(0.05, min(float(timeout), WEB_SEARCH_TIMEOUT))

    key = get_web_search_api_key()
    used_provider = False
    if has_real_key():
        try:
            resp = requests.get(SEARCH_PROVIDER_URL, params={"q": q}, timeout=t,
                                headers={**HTTP_HEADERS, "Authorization": "Bearer %s" % key})
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    items = [{"title": it.get("title", ""), "url": it.get("url", "")}
                             for it in data.get("results", [])[:5]]
                    return {"status": "ok", "source": "provider", "results": items}
                except Exception:
                    pass
            used_provider = True  # provider reachable but failed -> fall back below
        except requests.exceptions.Timeout:
            return _err("TIMEOUT", "the web search provider did not respond within %.1f seconds" % t)
        except requests.exceptions.RequestException:
            used_provider = True

    results, err = _ddg_search(q, t)
    if err:
        if used_provider:
            err["message"] = "web search provider unavailable; keyless fallback also failed - " + err["message"]
        return err
    if used_provider:
        return {"status": "ok", "source": "duckduckgo_fallback",
                "note": "provider unavailable; keyless fallback used", "results": results}
    source = "duckduckgo" if not has_real_key() else "provider"
    return {"status": "ok", "source": "duckduckgo",
            "note": "provider key is a placeholder; keyless search used" if not has_real_key() else "",
            "results": results}
