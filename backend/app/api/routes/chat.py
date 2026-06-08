from fastapi import APIRouter, HTTPException

from app.core.rag import query, get_indexed_document_count
from app.core.config import settings
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Realiza una consulta RAG sobre los documentos indexados.
    Retorna la respuesta generada por el LLM y las fuentes utilizadas.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    if get_indexed_document_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No hay documentos indexados. Sube un documento primero.",
        )

    try:
        answer, sources = query(
            question=request.question,
            document_id=request.document_id,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al consultar el modelo: {str(e)}",
        )

    return ChatResponse(
        answer=answer,
        sources=sources,
        model_used=settings.OLLAMA_LLM_MODEL,
    )
