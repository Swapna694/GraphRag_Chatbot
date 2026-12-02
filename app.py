import re
import logging
import numpy as np
import streamlit as st
from config import driver, embedder, llm, DB

st.set_page_config(page_title="GraphRAG Chatbot", page_icon="🕸️")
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

# ---------- Helpers ----------

@st.cache_data(ttl=600)
def all_entity_names():
    recs, _, _ = driver.execute_query(
        "MATCH (e:Entity) RETURN e.name AS name", database_=DB)
    return [r["name"] for r in recs]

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

def retrieve(question, k, top_facts):
    # Step 1: top chunks by vector search
    emb = embedder.encode(question).tolist()
    recs, _, _ = driver.execute_query(CHUNK_QUERY, emb=emb, k=k, database_=DB)
    chunks = [r.data() for r in recs]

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
        neighbours = {x for s, t, o in ranked1 for x in (s, o)} - set(names)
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
    return chunks, final, names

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
    q = standalone_question(question, history)
    chunks, facts, names = retrieve(q, k, top_facts)
    context = "TEXT:\n" + "\n\n".join(c["text"] for c in chunks)
    context += "\n\nGRAPH FACTS:\n" + "\n".join(f"{s} -{t}-> {o}" for s, t, o in facts)
    reply = llm(
        f"Context:\n{context}\n\nQuestion: {q}",
                system="Answer using only the provided context and graph facts. "
               "Facts may need to be combined across several steps "
               "(for example: A reports to B, and B reports to C, so A's manager reports to C). "
               "Chain them together to answer. "
               "If the context doesn't contain the answer, say you don't know.")
    return reply, q, chunks, facts, names

# ---------- UI ----------

st.title("🕸️ GraphRAG Chatbot")
st.caption("Neo4j Aura + Gemini + local embeddings")

k = st.sidebar.slider("Chunks to retrieve", 1, 8, 3)
top_facts = st.sidebar.slider("Max graph facts", 5, 40, 15)
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Ask about your documents..."):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the graph..."):
            reply, rewritten, chunks, facts, names = answer(
                question, st.session_state.messages, k, top_facts)
        st.write(reply)
        with st.expander("Sources and graph facts used"):
            st.caption(f"Search query: {rewritten}")
            st.caption(f"Entities found in question: {names}")
            for c in chunks:
                label = f"Score {c['score']:.2f}" if c["score"] is not None else "Entity match"
                st.markdown(f"**{label}**: {c['text']}")
            st.write("Facts used:")
            for s, t, o in facts:
                st.write(f"{s} -{t}-> {o}")
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]