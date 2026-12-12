from contextlib import asynccontextmanager
from fastapi import FastAPI
from openai import AsyncOpenAI

from app.agent import SHLRecommenderAgent
from app.catalog import CatalogStore
from app.config import settings
from app.models import ChatRequest, ChatResponse
from app.retrieval import BM25Retriever

agent: SHLRecommenderAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    client_kwargs = {
        "api_key": settings.openai_api_key,
        "max_retries": 1,
    }
    if settings.openai_base_url:
        client_kwargs["base_url"] = settings.openai_base_url

    client = AsyncOpenAI(**client_kwargs)
    # Pure local load — ZERO network calls at startup so /health passes offline in <1s
    catalog = CatalogStore.load(settings.catalog_path)
    retriever = BM25Retriever(catalog)
    agent = SHLRecommenderAgent(client=client, catalog=catalog, retriever=retriever)
    yield
    await client.close()


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    assert agent is not None, "Agent not initialized"
    return await agent.handle_chat(request.messages)