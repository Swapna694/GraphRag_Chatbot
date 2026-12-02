# GraphRAG Chatbot

Chatbot using Neo4j Aura, Gemini, and local embeddings.

## Setup
1. `python -m venv venv` and activate it
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in your values
4. `python ingest.py data/company_data.txt`
5. `streamlit run app.py`

## Files
- `config.py`: connections (Neo4j, embeddings, Gemini)
- `ingest.py`: chunk documents and build the graph
- `chat.py`: terminal chatbot
- `app.py`: Streamlit chat interface