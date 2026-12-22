"""Tool registry. The factory may attach only tools whose need it can justify from the
requirements (keyword evidence) and, for data tools, from the document folder itself."""
from __future__ import annotations

import ast
import datetime as dt
import json
import operator
import re
import urllib.parse
import urllib.request

from .textutil import tokenize


# ---------------------------------------------------------------- implementations
def _csv_lookup(args: dict, ctx: dict) -> dict:
    tables = ctx.get("tables", {})
    if not tables:
        return {"error": "no CSV tables loaded"}
    query = str(args.get("query", "")).strip()
    column = (args.get("column") or "").strip().lower()
    wanted = args.get("file")
    hits = []
    q_low = query.lower()
    q_toks = set(tokenize(query))
    for name, rows in tables.items():
        if wanted and wanted not in name:
            continue
        for row in rows:
            cells = {k: str(v) for k, v in row.items()}
            if column:
                cells = {k: v for k, v in cells.items() if k.lower() == column} or cells
            exact = any(v.lower() == q_low for v in cells.values())
            text = " ".join(cells.values())
            overlap = len(q_toks & set(tokenize(text))) / max(1, len(q_toks))
            if exact or overlap >= 0.5:
                hits.append((2.0 if exact else overlap, name, row))
    hits.sort(key=lambda h: -h[0])
    return {"query": query, "matches": [{"file": n, "row": r} for _, n, r in hits[:5]],
            "match_count": len(hits)}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_safe_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def _calculator(args: dict, ctx: dict) -> dict:
    expr = str(args.get("expression", "")).replace(",", "").replace("^", "**")
    expr = re.sub(r"(?<=[\d)])\s*[x\u00d7]\s*(?=[\d(])", "*", expr)
    expr = re.sub(r"[^0-9.+\-*/()% a-z_]", "", expr)
    try:
        value = _safe_eval(ast.parse(expr, mode="eval"))
    except Exception as exc:
        return {"expression": expr, "error": str(exc)}
    if isinstance(value, float):
        value = round(value, 4)
    return {"expression": expr, "result": value}


def _http_json(url: str, timeout: int = 15) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _weather(args: dict, ctx: dict) -> dict:
    try:
        lat, lon = args.get("latitude"), args.get("longitude")
        place = args.get("location")
        if (lat is None or lon is None) and place:
            g = _http_json("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + urllib.parse.quote(str(place)))
            if not g.get("results"):
                return {"error": f"location '{place}' not found"}
            lat, lon, place = g["results"][0]["latitude"], g["results"][0]["longitude"], g["results"][0]["name"]
        if lat is None or lon is None:
            return {"error": "need location or latitude/longitude"}
        w = _http_json(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                       "&current=temperature_2m,wind_speed_10m,weather_code&daily=temperature_2m_max,"
                       "temperature_2m_min,wind_speed_10m_max&forecast_days=3&timezone=auto")
        return {"location": place, "current": w.get("current"), "daily": w.get("daily"), "source": "open-meteo.com"}
    except Exception as exc:
        return {"error": f"weather API unavailable: {exc}"}


def _current_date(args: dict, ctx: dict) -> dict:
    today = ctx.get("today") or dt.date.today()
    return {"date": today.isoformat(), "weekday": today.strftime("%A")}


# ---------------------------------------------------------------- registry
REGISTRY = {
    "csv_lookup": {
        "fn": _csv_lookup,
        "description": "Look up rows in the agent's CSV tables (catalogues, price lists, inventories). "
                       "Use for exact records: part numbers, prices, stock, lead times.",
        "args": {"query": "text or exact ID to search for", "column": "optional column name to search in"},
        "requires_csv": True,
        "evidence": ["look up", "lookup", "catalogue", "catalog", "part number", "price", "stock", "inventory",
                     "sku", "item", "spare", "quantity", "table", "list price", "availability", "lead time"],
    },
    "calculator": {
        "fn": _calculator,
        "description": "Evaluate arithmetic, e.g. totals, quantities times prices, percentages, pro-rata amounts.",
        "args": {"expression": "arithmetic expression such as 12 * 45.5"},
        "requires_csv": False,
        "evidence": ["calculate", "calculation", "calculations", "compute", "total cost", "order total", "totals",
                     "cost of", "multiply", "how much would", "pro-rata", "prorate"],
    },
    "weather": {
        "fn": _weather,
        "description": "Current weather and 3-day forecast for a place (open-meteo.com, no key).",
        "args": {"location": "city or port name", "latitude": "optional", "longitude": "optional"},
        "requires_csv": False,
        "evidence": ["weather", "forecast", "wind speed", "temperature", "sea state", "storm", "rain"],
    },
    "current_date": {
        "fn": _current_date,
        "description": "Today's date and weekday. Use for deadlines, 'days until', delivery-by and expiry questions.",
        "args": {},
        "requires_csv": False,
        "evidence": ["today", "current date", "deadline", "days until", "how long until", "expiry", "expire",
                     "delivery date", "due date", "as of now", "this week", "calendar"],
    },
}


_NEGATION = re.compile(r"\b(no|not|never|without|don't|doesn't|isn't|aren't)\b(?:\W+\w+){0,3}\W*$")


def tool_evidence(name: str, text: str) -> list[str]:
    """Keywords in the requirements that justify a tool. A mention that is negated
    ('no weather data is needed') is not evidence."""
    low = text.lower()
    hits = []
    for kw in REGISTRY[name]["evidence"]:
        for m in re.finditer(r"\b" + re.escape(kw) + r"\b", low):
            if not _NEGATION.search(low[max(0, m.start() - 40):m.start()]):
                hits.append(kw)
                break
    return hits


def tool_specs(names: list[str]) -> str:
    lines = []
    for n in names:
        spec = REGISTRY[n]
        lines.append(f"- {n}: {spec['description']} Args: {json.dumps(spec['args'])}")
    return "\n".join(lines)


def run_tool(name: str, args: dict, ctx: dict) -> dict:
    if name not in REGISTRY:
        return {"error": f"unknown tool {name}"}
    try:
        return REGISTRY[name]["fn"](args or {}, ctx)
    except Exception as exc:  # a tool must never crash the agent
        return {"error": str(exc)}
