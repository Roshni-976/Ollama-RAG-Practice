# Ollama RAG Practice

A hands-on project exploring Retrieval-Augmented Generation (RAG) using locally hosted LLMs through Ollama.

## Experiments

### 1. PDF-based RAG (`own_rag.py`)
- Extracts text from PDF files using pdfplumber.
- Generates embeddings using Snowflake Arctic Embed.
- Retrieves relevant questions using cosine similarity.
- Uses Gemma 3 1B to generate answers based on retrieved context.

### 2. Embedding Similarity (`vectorllm.py`)
- Experiments with text embeddings.
- Explores similarity between text representations.

### 3. API Testing (`testingf.py`)
- Experiments with Ollama API connectivity and embeddings.

## Tech Stack
- Python
- Ollama
- Snowflake Arctic Embed (110M)
- Gemma 3 1B
- NumPy
- pdfplumber
- Requests

## Setup

1. Install [Ollama](https://ollama.com/).
2. Download the required models:

   `ollama pull snowflake-arctic-embed:110m`

   `ollama pull gemma3:1b`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Place your PDF files inside the `pdfs/` directory.
5. Run:

   `python own_rag.py`


## Note
This is a project built for my understanding of RAG concepts through implementation rather than creating on a high-level RAG framework.
I used an pdf which consists of questions from my course-work.
