from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.core.config import settings
from app.core.rag import check_ollama_connection, get_indexed_document_count
from app.api.routes import documents, chat
from app.models.schemas import HealthResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} iniciando...")
    ollama_ok = check_ollama_connection()
    if ollama_ok:
        logger.info(f"✅ Ollama conectado — LLM: {settings.OLLAMA_LLM_MODEL} | Embeddings: {settings.OLLAMA_EMBED_MODEL}")
    else:
        logger.warning("⚠️  Ollama no disponible. Verifica que esté corriendo.")
    yield
    # Shutdown
    logger.info("👋 Aplicación detenida.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Sistema RAG para análisis inteligente de documentos empresariales usando Ollama + LangChain + ChromaDB.",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rutas API
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    """Estado del sistema y conectividad con Ollama."""
    return HealthResponse(
        status="ok",
        ollama_connected=check_ollama_connection(),
        llm_model=settings.OLLAMA_LLM_MODEL,
        embed_model=settings.OLLAMA_EMBED_MODEL,
        documents_indexed=get_indexed_document_count(),
    )


@app.get("/", tags=["system"])
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
