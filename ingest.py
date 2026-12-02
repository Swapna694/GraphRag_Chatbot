import json, time, sys
from pypdf import PdfReader
from config import driver, embedder, llm, DB

driver.execute_query("""
CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
FOR (c:Chunk) ON (c.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 384,
                       `vector.similarity_function`: 'cosine'}}
""", database_=DB)

def load_text(path):
    if path.lower().endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return open(path, encoding="utf-8").read()

def chunk_text(text, size=800, overlap=100):
    return [text[i:i+size] for i in range(0, len(text), size - overlap)]

def extract_graph(chunk):
    prompt = f"""Extract entities and relationships from the text.
Return JSON in exactly this format:
{{"entities": [{{"name": "...", "type": "..."}}],
  "relations": [{{"source": "...", "target": "...", "type": "..."}}]}}
Use UPPER_SNAKE_CASE for relation types, for example WORKS_AT, LIVES_IN.

Text: {chunk}"""
    try:
        data = json.loads(llm(prompt, json_mode=True))
        return data.get("entities", []), data.get("relations", [])
    except Exception:
        return [], []

def ingest(path):
    name = path.split("/")[-1]
    for i, chunk in enumerate(chunk_text(load_text(path))):
        cid = f"{name}-{i}"
        emb = embedder.encode(chunk).tolist()
        entities, relations = extract_graph(chunk)

        driver.execute_query("""
            MERGE (d:Document {name: $doc})
            MERGE (c:Chunk {id: $cid})
            SET c.text = $text, c.embedding = $emb
            MERGE (d)-[:HAS_CHUNK]->(c)
        """, doc=name, cid=cid, text=chunk, emb=emb, database_=DB)

        for e in entities:
            if isinstance(e, dict) and "name" in e:
                driver.execute_query("""
                    MATCH (c:Chunk {id: $cid})
                    MERGE (n:Entity {name: $name})
                    SET n.type = $type
                    MERGE (c)-[:MENTIONS]->(n)
                """, cid=cid, name=e["name"], type=e.get("type", "Unknown"),
                    database_=DB)

        for r in relations:
            if isinstance(r, dict) and {"source", "target"} <= r.keys():
                driver.execute_query("""
                    MERGE (a:Entity {name: $s})
                    MERGE (b:Entity {name: $t})
                    MERGE (a)-[:RELATED_TO {type: $type}]->(b)
                """, s=r["source"], t=r["target"],
                    type=r.get("type", "RELATED"), database_=DB)

        print(f"Chunk {i} done: {len(entities)} entities, {len(relations)} relations")
        time.sleep(4)   # stay inside free-tier rate limits

if __name__ == "__main__":
    ingest(sys.argv[1] if len(sys.argv) > 1 else "data/notes.txt")
    print("Ingestion finished")