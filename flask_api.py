"""Flask REST API for the GraphRAG chatbot.

Run:   python flask_api.py
Then:  http://127.0.0.1:5000/health

Endpoints
  GET  /health        check that the server is running
  POST /chat          full answer + sources + graph facts + timings (JSON)
  POST /chat/stream   answer streamed as plain text while it is generated

Request body (JSON)
  {
    "question": "Where did she work before?",       required
    "history": [                                    optional, earlier messages
      {"role": "user", "content": "Who leads SmartAssist?"},
      {"role": "assistant", "content": "Ananya Das."}
    ],
    "k": 3,                                         optional, chunks to retrieve (1-8)
    "top_facts": 15                                 optional, max graph facts (5-40)
  }

The API keeps no memory between requests, so the client sends the history each time.
"""
from flask import Flask, request, jsonify, Response, stream_with_context
from rag import prepare, stream_reply

app = Flask(__name__)


def parse_request():
    """Reads and validates the JSON body. Returns (params, error_response)."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (jsonify(error="Send a JSON body"), 400)

    question = str(data.get("question", "")).strip()
    if not question:
        return None, (jsonify(error="'question' is required"), 400)

    history = data.get("history", [])
    if not isinstance(history, list) or not all(
            isinstance(m, dict) and "role" in m and "content" in m for m in history):
        return None, (jsonify(
            error="'history' must be a list of {'role': ..., 'content': ...}"), 400)

    try:
        k = max(1, min(8, int(data.get("k", 3))))
        top_facts = max(5, min(40, int(data.get("top_facts", 15))))
    except (TypeError, ValueError):
        return None, (jsonify(error="'k' and 'top_facts' must be numbers"), 400)

    return (question, history, k, top_facts), None


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/chat")
def chat():
    params, error = parse_request()
    if error:
        return error
    question, history, k, top_facts = params

    info = prepare(question, history, k, top_facts)
    reply = "".join(stream_reply(info))          # collect the streamed pieces
    return jsonify(
        answer=reply,
        search_query=info["query"],
        entities=info["names"],
        sources=[{"text": c["text"], "score": c["score"]} for c in info["chunks"]],
        facts=[{"source": s, "relation": t, "target": o} for s, t, o in info["facts"]],
        timings={name: round(value, 3) for name, value in info["timings"].items()},
    )


@app.post("/chat/stream")
def chat_stream():
    params, error = parse_request()
    if error:
        return error
    question, history, k, top_facts = params


    info = prepare(question, history, k, top_facts)
    return Response(stream_with_context(stream_reply(info)), mimetype="text/plain")


if __name__ == "__main__":
    # No debug mode: the auto-reloader would load the embedding model twice.
    app.run(host="127.0.0.1", port=5000)
