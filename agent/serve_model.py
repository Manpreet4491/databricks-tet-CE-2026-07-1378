"""Serving entry point for the TravelCo multi-agent (Task 11).

agent.py was written for notebooks, where `spark` is the live SparkSession. Model
Serving containers have no Spark runtime, so this file-based PythonModel logs the
agent with agent.py + tools.py as code_paths and replaces the SparkSession with a
_SparkShim backed by the Databricks Statement Execution API (SQL warehouse), which
works with the serving container's WorkspaceClient credentials.

predict() accepts any of:
  - {"messages": [{"role": "user", "content": "..."}, ...]}
  - {"input": "..."}   or   {"input": [{"role": "user", "content": "..."}]}
  - a bare string
and returns {"response", "tools_used", "evidence", "trace_id"}.

Secrets: the web-search key is read at runtime via tools.get_web_search_api_key()
(secret scope travel_tet); in the serving container that returns None and the tool
falls back to the keyless DuckDuckGo endpoint. The key is never logged or returned.
"""

import json
import os
import sys
import time

import mlflow

WAREHOUSE_ID = os.getenv("TET_WAREHOUSE_ID", "dccbccc3dc9ba3d5")
_STATEMENT_TIMEOUT_S = 180


class _Row(tuple):
    """Result row supporting both positional and column-name access."""

    _cols = ()

    def __new__(cls, values, columns):
        obj = super().__new__(cls, tuple(values))
        obj._cols = tuple(c.lower() for c in columns)
        return obj

    def __getattr__(self, name):
        key = name.lower()
        if key in self._cols:
            return self[self._cols.index(key)]
        raise AttributeError(name)

    def __getitem__(self, key):
        # agent.py accesses rows by column name (e.g. row["j"]) as well as position.
        if isinstance(key, str):
            k = key.lower()
            if k in self._cols:
                return tuple.__getitem__(self, self._cols.index(k))
            raise KeyError(key)
        return tuple.__getitem__(self, key)

    def asDict(self):
        return {self._cols[i]: self[i] for i in range(len(self))}


class _ShimResult:
    """Mimics the slice of the Spark DataFrame API the agent uses."""

    def __init__(self, rows, columns):
        self._rows = list(rows)
        self._columns = list(columns)

    def collect(self):
        return self._rows

    def first(self):
        return self._rows[0] if self._rows else None

    def toPandas(self):
        import pandas as pd
        return pd.DataFrame([tuple(r) for r in self._rows], columns=self._columns)


class _SparkShim:
    """spark.sql() replacement executed on a SQL warehouse via Statement Execution."""

    def __init__(self, workspace_client, warehouse_id=WAREHOUSE_ID):
        self._w = workspace_client
        self._warehouse_id = warehouse_id

    def _execute(self, sql):
        resp = self._w.statement_execution.execute_statement(
            warehouse_id=self._warehouse_id,
            statement=sql,
            wait_timeout="5s",
        )
        deadline = time.time() + _STATEMENT_TIMEOUT_S
        state = str(resp.status.state.value if resp.status and resp.status.state else "")
        while state.upper() in ("PENDING", "RUNNING") and time.time() < deadline:
            time.sleep(2)
            resp = self._w.statement_execution.get_statement(resp.statement_id)
            state = str(resp.status.state.value if resp.status and resp.status.state else "")
        if state.upper() != "SUCCEEDED":
            msg = ""
            if resp.status and getattr(resp.status, "error", None):
                msg = str(getattr(resp.status.error, "message", "") or "")
            raise RuntimeError("statement failed (state=%s): %s" % (state, msg[:500]))
        return resp

    def _rows_from_result(self, resp):
        cols = resp.manifest.schema.columns if resp.manifest and resp.manifest.schema else []
        columns = [c.name for c in cols]
        def _tn(c):
            v = getattr(c, "type_name", None)
            v = getattr(v, "value", v)  # unwrap ColumnInfoTypeName enum
            return str(v or "").upper()
        types = [_tn(c) for c in cols]
        rows = []
        result = resp.result
        if result is None:
            return _ShimResult([], columns)
        if result.data_array:
            for raw in result.data_array:
                rows.append(_Row([self._decode(v, t) for v, t in zip(raw, types)], columns))
        for link in (result.external_links or []):
            import requests
            r = requests.get(link.url, timeout=30)
            if r.status_code == 200:
                for raw in r.json():
                    rows.append(_Row([self._decode(v, t) for v, t in zip(raw, types)], columns))
        # follow chunked results
        guard = 0
        while result.next_chunk_index is not None and guard < 50:
            guard += 1
            time.sleep(1)
            resp = self._w.statement_execution.get_statement(resp.statement_id)
            result = resp.result
            if result is None or not result.external_links:
                break
            for link in result.external_links:
                import requests
                r = requests.get(link.url, timeout=30)
                if r.status_code == 200:
                    for raw in r.json():
                        rows.append(_Row([self._decode(v, t) for v, t in zip(raw, types)], columns))
            if result.next_chunk_index is None:
                break
        return _ShimResult(rows, columns)

    @staticmethod
    def _decode(value, type_name=None):
        # Mimic Spark Row semantics. STRING columns must stay raw strings -
        # agent.py parses to_json(...) output itself (json.loads(row["j"])) -
        # while numeric-ish columns arrive as JSON strings and are decoded.
        # JSON-typed cells the REST layer already parsed are re-serialized.
        tn = (type_name or "").upper()
        if isinstance(value, str):
            if tn in ("STRING", "JSON"):
                return value
            try:
                return json.loads(value)
            except Exception:
                return value
        if isinstance(value, (dict, list)):
            return json.dumps(value)
        return value

    def sql(self, sql):
        resp = self._execute(sql)
        return self._rows_from_result(resp)


class TravelCoServing(mlflow.pyfunc.PythonModel):
    """Wraps TravelCoAgent for Model Serving (no Spark in the container)."""

    def load_context(self, context):
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from databricks.sdk import WorkspaceClient

        import tools as tools_mod  # noqa: PLC0415 - serving-safe lazy import
        from agent import TravelCoAgent  # noqa: PLC0415

        self._w = WorkspaceClient()
        shim = _SparkShim(self._w, WAREHOUSE_ID)
        # tools.py must never build a SparkSession inside the serving container.
        tools_mod._spark_session = shim
        self._agent = TravelCoAgent(shim)
        self._agent.build_graph()

    @staticmethod
    def _normalize(model_input):
        if isinstance(model_input, str):
            return model_input, False
        if isinstance(model_input, dict):
            confirmed = bool(model_input.get("confirmed", False))
            if "messages" in model_input:
                msgs = model_input["messages"] or []
                for m in reversed(msgs):
                    if isinstance(m, dict) and m.get("role") == "user":
                        return str(m.get("content") or ""), confirmed
                raise ValueError("no user message in 'messages'")
            if "input" in model_input:
                val = model_input["input"]
                if isinstance(val, str):
                    return val, confirmed
                if isinstance(val, list):
                    for m in reversed(val):
                        if isinstance(m, dict) and m.get("role") == "user":
                            return str(m.get("content") or ""), confirmed
                    raise ValueError("no user message in 'input'")
                return str(val), confirmed
            raise ValueError("input must contain 'messages' or 'input', or be a string")
        if isinstance(model_input, list):
            for m in reversed(model_input):
                if isinstance(m, dict) and m.get("role") == "user":
                    return str(m.get("content") or ""), False
            raise ValueError("no user message in message list")
        # pandas DataFrame defensively
        to_dict = getattr(model_input, "to_dict", None)
        if callable(to_dict):
            recs = model_input.to_dict("records")
            if recs:
                return TravelCoServing._normalize(recs[0])
        raise ValueError("unsupported input type: %s" % type(model_input).__name__)

    def predict(self, context, model_input, params=None):
        request, confirmed = self._normalize(model_input)
        res = self._agent.run(request, confirmed=confirmed)
        return {
            "response": res.get("final_answer") or "",
            "tools_used": [tc.get("tool") for tc in (res.get("tool_calls") or [])],
            "evidence": [
                {"tag": e.get("tag"), "source": e.get("source")}
                for e in (res.get("evidence") or [])
            ],
            "trace_id": res.get("trace_id"),
        }


# Code-based logging entry point (MLflow 3.x): mlflow.pyfunc.log_model(python_model=<this file>)
# executes this file and uses the model set here; load_context/predict above are unchanged.
mlflow.models.set_model(TravelCoServing())
