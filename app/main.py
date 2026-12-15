"""FastAPI app with POST /ask and GET /health."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import config
from app.chunking import load_chunks
from app.generation import Generator
from app.retrieval import Retriever

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load and embed all the documents once when the server starts.
    # With about 100 chunks this only takes a few seconds.
    chunks = load_chunks(config.DOCS_DIR)
    state["retriever"] = Retriever(chunks, config.EMBEDDING_MODEL)
    state["generator"] = Generator()
    yield
    state.clear()


app = FastAPI(title="Ask the Documents", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")

    hits = state["retriever"].search(question, k=config.TOP_K)
    try:
        return state["generator"].answer(question, hits)
    except Exception as error:
        # The LLM call failed. The provider might be down, we hit the rate limit,
        # or the API key is wrong. We return a 502 with the error message.
        raise HTTPException(status_code=502, detail=f"LLM call failed: {error}") from error


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks": len(state["retriever"].chunks),
        "llm": config.LLM_MODEL,
    }
