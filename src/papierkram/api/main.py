"""FastAPI app. Routes only: the logic lives in retrieval/, prompts.py and llm.py.

Run with:  uv run uvicorn papierkram.api.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models import BaseChatModel

from papierkram.api.schemas import ChatRequest, ChatResponse, HealthResponse, SourceChunk
from papierkram.config import get_settings
from papierkram.llm import get_chat_model, get_embeddings
from papierkram.prompts import ANSWER_PROMPT, build_context
from papierkram.retrieval.hybrid import HybridRetriever
from papierkram.retrieval.vector_store import ChromaVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once at startup. Replaces the old global `_state` dict and get_state()."""
    settings = get_settings()
    store = ChromaVectorStore(settings.chroma_dir, settings.collection_name)
    app.state.retriever = HybridRetriever(store, get_embeddings(settings))
    app.state.llm = get_chat_model(settings)
    yield


app = FastAPI(title="Papierkram API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependencies. Routes ask for these instead of reading globals, so tests can swap in fakes.
def get_retriever(request: Request) -> HybridRetriever:
    return request.app.state.retriever


def get_llm(request: Request) -> BaseChatModel:
    return request.app.state.llm


RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]
LLMDep = Annotated[BaseChatModel, Depends(get_llm)]


@app.get("/health", response_model=HealthResponse)
def health(retriever: RetrieverDep) -> HealthResponse:
    return HealthResponse(status="ok", indexed_chunks=retriever.size)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, retriever: RetrieverDep, llm: LLMDep) -> ChatResponse:
    settings = get_settings()
    allowed = set(req.sources) if req.sources else None
    chunks = retriever.retrieve(req.question, k=settings.top_k, allowed_sources=allowed)

    prompt = ANSWER_PROMPT.format(context=build_context(chunks), question=req.question)
    answer = llm.invoke(prompt).content

    return ChatResponse(
        answer=str(answer),
        sources=[SourceChunk(source=c.source, chunk_index=c.chunk_index, text=c.text) for c in chunks],
    )
