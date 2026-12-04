# rag-project
i build my rag application by using langchain
# Java PDF Q&A - Naive RAG with LangChain

Ask questions from a Java PDF, AI answers only from PDF.

## How it works
PDF -> Chunking (500) -> Embedding (all-MiniLM-L6-v2) -> InMemoryVectorStore -> Retrieval (Top 4) -> GPT-OSS-20B

## How to run
pip install -r requirements.txt
python rag.py
