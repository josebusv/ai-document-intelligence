from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class DocumentInfo(BaseModel):
    id: str
    filename: str
    size_bytes: int
    num_chunks: int
    uploaded_at: datetime
    status: str  # "processing" | "ready" | "error"


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    message: str


class DeleteResponse(BaseModel):
    document_id: str
    message: str


class ChatRequest(BaseModel):
    question: str
    document_id: Optional[str] = None  # None = busca en todos los documentos


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    page: Optional[int] = None
    content: str  # extracto relevante


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model_used: str


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    llm_model: str
    embed_model: str
    documents_indexed: int
