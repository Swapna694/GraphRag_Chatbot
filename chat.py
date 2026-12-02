from config import driver, embedder, llm, DB

RETRIEVAL_QUERY = """
CALL db.index.vector.queryNodes('chunk_embeddings', 3, $emb)
YIELD node AS chunk, score
OPTIONAL MATCH (chunk)-[:MENTIONS]->(e:Entity)
OPTIONAL MATCH (e)-[r:RELATED_TO]-(other:Entity)
RETURN chunk.text AS text,
       collect(DISTINCT e.name) AS entities,
       collect(DISTINCT e.name + ' -' + r.type + '-> ' + other.name) AS facts
"""

def retrieve(question):
    emb = embedder.encode(question).tolist()
    records, _, _ = driver.execute_query(RETRIEVAL_QUERY, emb=emb, database_=DB)
    return "\n\n".join(
        f"TEXT: {r['text']}\nENTITIES: {r['entities']}\nGRAPH FACTS: {r['facts']}"
        for r in records)

def answer(question):
    context = retrieve(question)
    return llm(
        f"Context:\n{context}\n\nQuestion: {question}",
        system="Answer using only the provided context. "
               "If the context doesn't contain the answer, say you don't know.")

if __name__ == "__main__":
    while True:
        q = input("You: ")
        if q.lower() in ("exit", "quit"):
            break
        print("Bot:", answer(q), "\n")

def answer(question):
    context = retrieve(question)
    print("\n--- CONTEXT ---\n", context, "\n---------------\n")
    return llm(
        f"Context:\n{context}\n\nQuestion: {question}",
        system="Answer using only the provided context. "
               "If the context doesn't contain the answer, say you don't know.")