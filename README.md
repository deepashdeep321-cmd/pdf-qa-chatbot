# PDF Q&A Chatbot

Ask questions about any PDF and get answers grounded in the document itself, using
LangChain for retrieval and Claude for answering.

## How it works
1. **Load** — the PDF is read page by page.
2. **Chunk** — long text is split into overlapping ~1000-character chunks so no
   sentence gets cut off awkwardly and context isn't lost at the edges.
3. **Embed** — each chunk is converted into a vector (a list of numbers that
   captures its meaning) using a free local model (`all-MiniLM-L6-v2`).
4. **Store** — vectors are stored in a FAISS index for fast similarity search.
5. **Retrieve** — when you ask a question, it's embedded too, and the 4 most
   similar chunks are pulled from the index.
6. **Answer** — those chunks + your question are sent to Claude, which answers
   using only that context.

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env
# then open .env and paste your key from https://console.anthropic.com/

# 4. Run it
python app.py path/to/your.pdf
```

## Example session

```
Ready! Ask questions about the PDF (type 'exit' to quit).

You: What is this document about?
Claude: ...answer grounded in the PDF...
(Answer drawn from page(s): [1, 2])
```

## What I learned building this
- How Retrieval-Augmented Generation (RAG) works end-to-end
- Chunking strategy and why overlap matters
- Using embeddings for semantic search vs. keyword search
- Building a LangChain retrieval chain
- Working with the Claude API

## Possible next steps
- Wrap this in a simple web UI (React/HTML) instead of the command line
- Support multiple PDFs at once
- Add citations with exact page + line references
- Deploy it as a small web app
