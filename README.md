# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chat assistant that answers questions grounded in your own uploaded documents (PDF or TXT). Built as part of MSBA 6155 (Generative AI in Business), Carlson School of Management, University of Minnesota.

Upload a document, ask questions about it, and get answers sourced directly from the content — with the model explicitly refusing to answer questions outside the document's scope.

## How It Works

```
Upload PDF/TXT
      ↓
document_processor.py   → loads and splits the document into ~1500-character chunks
      ↓
embedding_indexer.py    → converts chunks into vector embeddings, stores them in FAISS
      ↓
rag_chain.py             → retrieves the top-5 most relevant chunks for a query,
                            passes them to the LLM to generate a grounded answer
      ↓
chatbot.py                → manages conversation history
      ↓
ragapp.py                  → Streamlit web interface tying everything together
```

## Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangChain (LCEL) |
| Vector Store | FAISS |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local, no API cost) |
| LLM | Groq API — `llama-3.3-70b-versatile` |
| Web UI | Streamlit |
| Document Loading | `pypdf` / `PyPDF2` |

This project intentionally avoids any Azure dependency — both the embedding model (local HuggingFace) and the LLM (Groq) run outside of Azure, making the stack fully portable and free to run.

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/tom666d/rag-chatbot.git
cd rag-chatbot
python3 -m venv msbaenv
source msbaenv/bin/activate   # Windows: msbaenv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: `sentence-transformers` pulls in `torch`, so the first install may take a while (~800MB).

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your own Groq API key:

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=your-groq-api-key-here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_DEPLOYMENT=llama-3.3-70b-versatile
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 4. Run the app

```bash
streamlit run ragapp.py
```

The app will open automatically at `http://localhost:8501`. Upload a PDF or TXT file and start asking questions.

## Demo
 
Uploading the ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) paper and asking questions about it:
 
**Grounded answer** — the model correctly summarizes the Transformer architecture straight from the paper's content:
 
![RAG Chatbot answering a question about the Transformer architecture](screenshots/demo-qa.png)
 
**Refuses out-of-scope questions** — when asked something unrelated to the uploaded document, the model honestly says it doesn't know instead of hallucinating an answer:
 
![RAG Chatbot declining to answer a question outside the document's scope](screenshots/demo-reject.png)

## Project Structure

```
rag-chatbot/
├── .env.example           # template for required environment variables
├── .gitignore
├── chatbot.py              # conversation history management
├── document_processor.py   # document loading & chunking
├── embedding_indexer.py    # embeddings + FAISS vector store
├── rag_chain.py             # retrieval + LLM chain (LCEL)
├── ragapp.py                 # Streamlit UI (entry point)
└── requirements.txt
```

## Notes

- Vector store (`vectorstore/`) is created locally at runtime and is not committed to version control.
- The system prompt is configured to answer only from retrieved document context — if the answer isn't in the uploaded document, the model will say so rather than hallucinate.
