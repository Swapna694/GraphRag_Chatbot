import logging
import streamlit as st
from config import driver, embedder, llm, DB

logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)  # hide deprecation noise

RETRIEVAL_QUERY = """
CALL db.index.vector.queryNodes('chunk_embeddings', $k, $emb)
YIELD node AS chunk, score
OPTIONAL MATCH (chunk)-[:MENTIONS]->(e:Entity)
OPTIONAL MATCH (e)-[r1:RELATED_TO]->(o1:Entity)
OPTIONAL MATCH (e)<-[r2:RELATED_TO]-(o2:Entity)
RETURN chunk.text AS text, score,
       collect(DISTINCT e.name) AS entities,
       collect(DISTINCT e.name + ' -' + r1.type + '-> ' + o1.name) +
       collect(DISTINCT o2.name + ' -' + r2.type + '-> ' + e.name) AS facts
"""

def retrieve(question, k):
    emb = embedder.encode(question).tolist()
    records, _, _ = driver.execute_query(RETRIEVAL_QUERY, emb=emb, k=k, database_=DB)
    return [r.data() for r in records]

def standalone_question(question, history):
    """Rewrite follow-ups like 'where is it?' into a full question."""
    if not history:
        return question
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    return llm(
        f"Chat history:\n{chat}\n\nNew question: {question}\n\n"
        "Rewrite the new question so it makes sense on its own. "
        "Return only the rewritten question.").strip()

def answer(question, history, k):
    q = standalone_question(question, history)
    hits = retrieve(q, k)
    context = "\n\n".join(
        f"TEXT: {h['text']}\nENTITIES: {h['entities']}\nGRAPH FACTS: {h['facts']}"
        for h in hits)
    reply = llm(
        f"Context:\n{context}\n\nQuestion: {q}",
        system="Answer using only the provided context and graph facts. "
               "If the context doesn't contain the answer, say you don't know.")
    return reply, q, hits

# ---------- UI ----------
st.set_page_config(page_title="GraphRAG Chatbot", page_icon="🕸️")
st.title("🕸️ GraphRAG Chatbot")
st.caption("Neo4j Aura + Gemini + local embeddings")

k = st.sidebar.slider("Chunks to retrieve", 1, 8, 3)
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
            reply, rewritten, hits = answer(question, st.session_state.messages, k)
        st.write(reply)
        with st.expander("Sources and graph facts used"):
            st.caption(f"Search query: {rewritten}")
            for h in hits:
                st.markdown(f"**Score {h['score']:.2f}**: {h['text']}")
                st.write("Facts:", h["facts"])
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]