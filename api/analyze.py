"""Vercel serverless function: complaint triage.

GET  /api/analyze  -> health check plus the product/issue lists for the form
POST /api/analyze  {"text": "...", "product": optional, "issue": optional}
                   -> template check, team, topic and relief-risk band

The models load once per warm container (a cold start takes a few seconds).
"""
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

MAX_CHARS = 5000

_ANALYZER = None
_LOAD_ERROR = None


def get_analyzer():
    global _ANALYZER, _LOAD_ERROR
    if _ANALYZER is None and _LOAD_ERROR is None:
        try:
            from complaints.service import ComplaintAnalyzer
            _ANALYZER = ComplaintAnalyzer()
        except Exception as exc:  # noqa: BLE001 - reported to the client
            _LOAD_ERROR = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()
    return _ANALYZER


def analyze(payload):
    a = get_analyzer()
    if a is None:
        return 500, {"error": "Models unavailable", "detail": _LOAD_ERROR}

    from complaints.service import AUTO_ROUTE_CONFIDENCE

    text = str(payload.get("text") or "")[:MAX_CHARS]
    product = payload.get("product") or None
    if product not in a.issues_by_product:
        product = None
    issue = payload.get("issue") or None
    if not product or issue not in a.issues_by_product.get(product, []):
        issue = None

    try:
        r = a.analyze(text, product, issue)
    except ValueError as exc:
        return 400, {"error": str(exc)}

    return 200, {
        "template": {"isTemplate": r.is_template, "nearCopies": r.n_twins,
                     "maxSimilarity": round(r.max_similarity, 3)},
        "routing": {"team": r.team, "confidence": round(r.team_confidence, 4),
                    "autoRoute": r.auto_route, "threshold": AUTO_ROUTE_CONFIDENCE,
                    "ranking": [[t, round(p, 4)] for t, p in r.team_ranking]},
        "topic": {"name": r.topic, "weight": round(r.topic_weight, 4)},
        "relief": {"band": r.relief_band, "score": round(r.relief_probability, 3),
                   "productUsed": r.product_used, "baseRate": round(a.relief_base_rate, 4)},
        "cleanedText": r.text,
    }


class handler(BaseHTTPRequestHandler):  # noqa: N801 - Vercel requires this name
    def _send(self, status, body):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        a = get_analyzer()
        self._send(200 if a else 500, {
            "status": "ok" if a else "error",
            "detail": _LOAD_ERROR,
            "issuesByProduct": a.issues_by_product if a else {},
        })

    def do_POST(self):  # noqa: N802
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 50_000)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError
        except (ValueError, TypeError):
            return self._send(400, {"error": "Invalid JSON body"})
        try:
            status, body = analyze(payload)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            status, body = 500, {"error": "Analysis failed"}
        self._send(status, body)
