import os, time
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
import logging
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

load_dotenv()

DB = os.getenv("NEO4J_DATABASE", "neo4j")
LLM_MODEL = "gemini-3.1-flash-lite"   # if this name errors, check AI Studio for the current free model

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
)
embedder = SentenceTransformer("all-MiniLM-L6-v2")   # free, local, 384 dims
gclient = genai.Client()                             # reads GOOGLE_API_KEY

def llm(prompt, json_mode=False, system=None):
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json" if json_mode else None,
    )
    for attempt in range(3):
        try:
            return gclient.models.generate_content(
                model=LLM_MODEL, contents=prompt, config=cfg).text
        except Exception as e:
            msg = str(e)
            if "404" in msg or "NOT_FOUND" in msg or "API key" in msg:
                raise RuntimeError(f"Fix this, don't retry: {msg}")  # stop immediately
            print("LLM error, retrying in 15s:", msg[:200])
            time.sleep(15)   # fine for 429 rate limits
    raise RuntimeError("LLM failed 3 times")