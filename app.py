"""
PDF Q&A Chatbot
----------------
Loads a PDF, splits it into chunks, embeds those chunks locally,
and lets you ask questions about the PDF using Gemini.

Usage:
    python app.py path/to/your.pdf
"""

import sys
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def build_qa_chain(pdf_path: str):
    print(f"Loading {pdf_path} ...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks.")

    print("Creating embeddings (first run downloads a small model)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

    return vectorstore, llm


def main():
    if len(sys.argv) < 2:
        print("Usage: python app.py path/to/your.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    if not os.getenv("GOOGLE_API_KEY"):
        print("Missing GOOGLE_API_KEY. Add it to a .env file.")
        sys.exit(1)

    vectorstore, llm = build_qa_chain(pdf_path)

    print("\nReady! Ask questions about the PDF (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        relevant_docs = vectorstore.similarity_search(question, k=4)
        context = "\n\n".join(doc.page_content for doc in relevant_docs)
        pages_used = sorted({doc.metadata.get("page", "?") for doc in relevant_docs})

        prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}"""

        response = llm.invoke(prompt)
        answer_text = response.content
        if isinstance(answer_text, list):
            answer_text = "".join(part.get("text", "") for part in answer_text if isinstance(part, dict))

        print(f"\nGemini: {answer_text}\n")
        print(f"(Answer drawn from page(s): {pages_used})\n")


if __name__ == "__main__":
    main()