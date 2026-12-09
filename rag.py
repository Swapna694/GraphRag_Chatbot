"""Retrieval and answering logic, shared by app.py (Streamlit) and evaluate.py.

Every stage is timed with time.perf_counter() so the app can show real latency.
"""
import re
import time
import logging
import numpy as np
from config import driver, embedder, llm, llm_stream, DB
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)  # hide deprecation noise

# ---------- Queries ----------

# 1) Vector search: top chunks plus the entities each chunk mentions
CHUNK_QUERY = """
CALL db.index.vector.queryNodes('chunk_embeddings', $k, $emb)
YIELD node AS chunk, score
RETURN chunk.text AS text, score,
       [(chunk)-[:MENTIONS]->(e:Entity) | e.name] AS entities
"""

# 2) All relationships of the named entities, with the true direction
FACTS_OF = """
MATCH (e:Entity)-[r:RELATED_TO]-(o:Entity)
WHERE e.name IN $names
RETURN DISTINCT startNode(r).name AS s, r.type AS t, endNode(r).name AS o
"""

# 3) Shortest paths between two named entities
PATH_FACTS = """
MATCH (a:Entity {name: $a}), (b:Entity {name: $b})
MATCH p = allShortestPaths((a)-[:RELATED_TO*..4]-(b))
WITH p LIMIT 10
UNWIND relationships(p) AS r
RETURN DISTINCT startNode(r).name AS s, r.type AS t, endNode(r).name AS o
"""

# 4) Chunks that mention several of the named entities together
ENTITY_CHUNKS = """
MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
WHERE e.name IN $names
WITH c, count(DISTINCT e) AS n
WHERE n >= $min_n
RETURN c.text AS text, n
ORDER BY n DESC
LIMIT 3
"""

SYSTEM_PROMPT = (
    "Answer using only the provided context and graph facts. "
    "Facts may need to be combined across several steps "
    "(for example: A reports to B, and B reports to C, so A's manager reports to C). "
    "Chain them together to answer. "
    "If the context doesn't contain the answer, say you don't know."
)

# ---------- Helpers ----------

_names_cache = {"time": 0.0, "names": []}


def all_entity_names():
    """Entity names, cached for 10 minutes so we don't query Neo4j every time."""
    if time.time() - _names_cache["time"] > 600:
        recs, _, _ = driver.execute_query(
            "MATCH (e:Entity) RETURN e.name AS name", database_=DB)
        _names_cache["names"] = [r["name"] for r in recs]
        _names_cache["time"] = time.time()
    return _names_cache["names"]


def _tokens(text):
    # lowercase words, trailing "s" removed so "labs" matches "lab"
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower())}


def find_entities(question):
    """Entities whose every word appears in the question."""
    q = _tokens(question)
    return [n for n in all_entity_names() if n and _tokens(n) <= q]


def rank_facts(question, facts, top_n):
    """Keep only the facts most relevant to the question."""
    facts = list(set(facts))
    if len(facts) <= top_n:
        return facts
    q = embedder.encode(question, normalize_embeddings=True)
    texts = [f"{s} {t.replace('_', ' ').lower()} {o}" for s, t, o in facts]
    sims = embedder.encode(texts, normalize_embeddings=True, batch_size=64) @ q
    ql = question.lower()
    for i, (s, t, o) in enumerate(facts):      # boost facts about named entities
        if s.lower() in ql or o.lower() in ql:
            sims[i] += 0.2
    best = np.argsort(-sims)[:top_n]
    return [facts[i] for i in best]


# ---------- Retrieval ----------

def retrieve(question, k, top_facts, tm=None):
    """Returns (chunks, facts, entity_names). Fills `tm` with stage timings in seconds."""
    tm = {} if tm is None else tm

    # Step 1: embed the question, then vector search for the top chunks
    s = time.perf_counter()
    emb = embedder.encode(question).tolist()
    tm["embed"] = time.perf_counter() - s

    s = time.perf_counter()
    recs, _, _ = driver.execute_query(CHUNK_QUERY, emb=emb, k=k, database_=DB)
    chunks = [r.data() for r in recs]
    tm["vector_search"] = time.perf_counter() - s

    # Everything below is the graph part
    s = time.perf_counter()

    # Step 2: entities named in the question (fallback: entities in the chunks)
    named = find_entities(question)
    names = named or list({n for c in chunks for n in c["entities"]})

    # Step 3: extra chunks that mention the named entities
    if named:
        extra, _, _ = driver.execute_query(
            ENTITY_CHUNKS, names=named, min_n=min(len(named), 2), database_=DB)
        seen = {c["text"] for c in chunks}
        for r in extra:
            if r["text"] not in seen:
                chunks.append({"text": r["text"], "score": None, "entities": []})

    # Step 4: hop 1 = facts of the named entities
    rows, _, _ = driver.execute_query(FACTS_OF, names=names, database_=DB)
    hop1 = [(r["s"], r["t"], r["o"]) for r in rows]
    ranked1 = rank_facts(question, hop1, top_facts)

    # Step 5: hop 2 = facts of the neighbours (only when the question named entities)
    ranked2 = []
    if named:
        neighbours = {x for s_, t_, o_ in ranked1 for x in (s_, o_)} - set(names)
        if neighbours:
            rows, _, _ = driver.execute_query(
                FACTS_OF, names=list(neighbours)[:25], database_=DB)
            seen_facts = set(hop1)
            hop2 = [(r["s"], r["t"], r["o"]) for r in rows
                    if (r["s"], r["t"], r["o"]) not in seen_facts]
            ranked2 = rank_facts(question, hop2, top_facts)

    # Step 6: paths between each pair of named entities (always kept)
    path_facts = []
    pair_names = names[:4]
    for i in range(len(pair_names)):
        for j in range(i + 1, len(pair_names)):
            rows, _, _ = driver.execute_query(
                PATH_FACTS, a=pair_names[i], b=pair_names[j], database_=DB)
            path_facts += [(r["s"], r["t"], r["o"]) for r in rows]

    final = list(dict.fromkeys(path_facts + ranked1 + ranked2))
    tm["graph"] = time.perf_counter() - s
    return chunks, final, names


# ---------- Answering ----------

def standalone_question(question, history):
    """Rewrite follow-ups like 'where is it?' into a full question."""
    if not history:
        return question
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    return llm(
        f"Chat history:\n{chat}\n\nNew question: {question}\n\n"
        "Rewrite the new question so it makes sense on its own. "
        "Return only the rewritten question.").strip()


def answer(question, history, k, top_facts):
    """Full pipeline. Returns a dict with the reply, evidence and timings (seconds)."""
    tm = {}
    t0 = time.perf_counter()

    s = time.perf_counter()
    q = standalone_question(question, history)
    tm["rewrite"] = time.perf_counter() - s

    chunks, facts, names = retrieve(q, k, top_facts, tm)

    context = "TEXT:\n" + "\n\n".join(c["text"] for c in chunks)
    context += "\n\nGRAPH FACTS:\n" + "\n".join(f"{s_} -{t_}-> {o_}" for s_, t_, o_ in facts)

    s = time.perf_counter()
    reply = llm(f"Context:\n{context}\n\nQuestion: {q}", system=SYSTEM_PROMPT)
    tm["llm"] = time.perf_counter() - s

    tm["total"] = time.perf_counter() - t0
    return {"reply": reply, "query": q, "chunks": chunks,
            "facts": facts, "names": names, "timings": tm}


def prepare(question, history, k, top_facts):
    """Everything before Gemini: rewrite, retrieval, and building the context."""
    tm = {}
    t0 = time.perf_counter()

    s = time.perf_counter()
    q = standalone_question(question, history)
    tm["rewrite"] = time.perf_counter() - s

    chunks, facts, names = retrieve(q, k, top_facts, tm)

    context = "TEXT:\n" + "\n\n".join(c["text"] for c in chunks)
    context += "\n\nGRAPH FACTS:\n" + "\n".join(
        f"{s_} -{t_}-> {o_}" for s_, t_, o_ in facts)
    return {"query": q, "context": context, "chunks": chunks,
            "facts": facts, "names": names, "timings": tm, "t0": t0}


def stream_reply(info):
    """Yields the answer piece by piece, and records timings in info['timings']."""
    tm = info["timings"]
    s = time.perf_counter()
    first = True
    for piece in llm_stream(
            f"Context:\n{info['context']}\n\nQuestion: {info['query']}",
            system=SYSTEM_PROMPT):
        if first:
            tm["first_token"] = time.perf_counter() - info["t0"]   # time to first word
            first = False
        yield piece
    tm["llm"] = time.perf_counter() - s
    tm["total"] = time.perf_counter() - info["t0"]
    tm.setdefault("first_token", tm["total"])