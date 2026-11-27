# FinSight.ai

**FinSight.ai** is a Retrieval-Augmented Generation (RAG) web application for discovering, summarizing, and querying academic research on stock price prediction, quantitative finance, and algorithmic trading.

## Features

- **Paper Finder (Recommendation Mode):** Retrieves the top matching research papers from a ChromaDB vector store (`all-MiniLM-L6-v2` embeddings) and generates a comparative summary explaining why each paper is relevant.
- **Paper Q&A Mode:** Answers specific research questions grounded in retrieved paper excerpts and metadata.
- **Direct LLM Mode:** Queries the LLM directly for quick conceptual explanations without retrieval overhead.
- **Interactive UI:** One-click sample query chips, copyable AI responses, and direct links to source publications.

## Architecture

- **Frontend (`UI/stockai-app`):** Angular 17 + Bootstrap 5 (`localhost:8080` in Docker / `localhost:4200` in dev)
- **Backend (`backend/`):** Flask REST API + LangChain + ChromaDB (`localhost:3000`)
  - `GET /health` — Service health check
  - `GET /recommendation?question=...&k=3` — Retrieve relevant papers with abstracts and build a recommendation prompt
  - `GET /qa?question=...&k=3` — Retrieve relevant paper chunks and build a grounded Q&A prompt

## Running Locally

### Prerequisites
- Docker and Docker Compose
- An OpenAI API key (and optionally a Hugging Face token via `HUGGINGFACEHUB_API_TOKEN`)

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/jprajwal1126/FinSight-AI.git
   cd FinSight-AI
   ```
2. Add your OpenAI API key in `UI/stockai-app/src/constants/app.constants.ts` (`openAIKey`).
3. Build and start the services:
   ```bash
   docker-compose build
   docker-compose up
   ```
4. Open `http://localhost:8080` in your browser.
