"""FastAPI app. Routes only: the logic lives in retrieval/, prompts.py and llm.py.

Run with:  uv run uvicorn papierkram.api.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from papierkram.api.schemas import ChatRequest, ChatResponse, HealthResponse, SourceChunk
from papierkram.config import get_settings
from papierkram.letters.extract import LetterFields, extract_fields
from papierkram.letters.ocr import read_letter
from papierkram.letters.redact import redact
from papierkram.llm import get_chat_model, get_embeddings
from papierkram.prompts import ANSWER_PROMPT, build_context
from papierkram.retrieval.hybrid import HybridRetriever
from papierkram.retrieval.vector_store import ChromaVectorStore

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB: a phone photo is usually well under 10
MAX_LETTER_CHARS = 18_000  # about 6 full pages; must fit in llm_num_ctx together with the prompt
FILE_TYPES = {"application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg"}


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


async def read_upload(request: Request) -> bytes:
    """Collect the request body in memory and stop as soon as it is over the limit.

    Not FastAPI's UploadFile: that writes files over 1 MB to a temporary file, and letters must not touch
    the disk. It also receives the whole file before our code could check the size.
    """
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    return bytes(data)


RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]
LLMDep = Annotated[BaseChatModel, Depends(get_llm)]
UploadDep = Annotated[bytes, Depends(read_upload)]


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


@app.post("/letter", response_model=LetterFields)
def letter(request: Request, data: UploadDep, llm: LLMDep) -> LetterFields:
    """Read, redact and extract one letter. Send the file itself as the body, with its Content-Type.

    Nothing is stored. `def`, not `async def`: OCR and the model take seconds, and FastAPI runs a plain
    `def` in a separate thread, so other requests are not blocked.
    """
    suffix = FILE_TYPES.get(request.headers.get("content-type", "").split(";")[0])
    if suffix is None:
        raise HTTPException(415, "Please upload a PDF, PNG or JPG.")

    # Only the reading step is inside this try. A broken model answer is also a kind of ValueError,
    # and it must not be reported to the user as a problem with their file.
    try:
        text = read_letter(data, f"letter{suffix}")
    except ValueError as error:
        raise HTTPException(422, f"Could not read the letter: {error}") from error
    if len(text) > MAX_LETTER_CHARS:
        raise HTTPException(422, "The letter is too long. Please upload only the main pages.")

    try:
        return extract_fields(redact(text), llm)
    except httpx.ConnectError as error:
        raise HTTPException(503, "The language model is not running.") from error
    except OutputParserException as error:
        raise HTTPException(502, "The language model gave an unusable answer. Please try again.") from error
