import streamlit as st
# from rag import answer
from rag import prepare, stream_reply

st.set_page_config(page_title="GraphRAG Chatbot", page_icon="🕸️")
st.title("🕸️ GraphRAG Chatbot")
st.caption("Neo4j Aura + Gemini + local embeddings")


def fmt_timing(tm):
    retrieval = tm["embed"] + tm["vector_search"] + tm["graph"]
    return (f"⏱ first word {tm['first_token']:.2f}s · {tm['total']:.2f}s total · "
            f"rewrite {tm['rewrite']:.2f}s · retrieval {retrieval:.2f}s "
            f"(embed {tm['embed']:.2f}, vector {tm['vector_search']:.2f}, "
            f"graph {tm['graph']:.2f}) · Gemini {tm['llm']:.2f}s")


# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latencies" not in st.session_state:
    st.session_state.latencies = []

# ---------- Sidebar ----------
k = st.sidebar.slider("Chunks to retrieve", 1, 8, 3)
top_facts = st.sidebar.slider("Max graph facts", 5, 40, 15)
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.session_state.latencies = []
stats = st.sidebar.empty()      # filled at the end so it always shows the latest numbers

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("timing"):
            st.caption(m["timing"])

# ---------- New question ----------
if question := st.chat_input("Ask about your documents..."):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the graph..."):
            info = prepare(question, st.session_state.messages, k, top_facts)
        reply = st.write_stream(stream_reply(info))      # words appear as they arrive
        timing = fmt_timing(info["timings"])             # filled once streaming ends
        st.caption(timing)
        with st.expander("Sources and graph facts used"):
            st.caption(f"Search query: {info['query']}")
            st.caption(f"Entities found in question: {info['names']}")
            for c in info["chunks"]:
                label = f"Score {c['score']:.2f}" if c["score"] is not None else "Entity match"
                st.markdown(f"**{label}**: {c['text']}")
            st.write("Facts used:")
            for s, t, o in info["facts"]:
                st.write(f"{s} -{t}-> {o}")
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply, "timing": timing},
    ]
    st.session_state.latencies.append(info["timings"]["total"])

# ---------- Sidebar latency summary ----------
lat = st.session_state.latencies
if lat:
    stats.markdown(
        "**Latency (this session)**\n\n"
        f"- Last: {lat[-1]:.2f}s\n"
        f"- Average: {sum(lat) / len(lat):.2f}s\n"
        f"- Slowest: {max(lat):.2f}s\n"
        f"- Questions: {len(lat)}"
    )
