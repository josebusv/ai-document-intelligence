import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.core.config import settings
from app.core.rag import index_document, list_documents, delete_document
from app.models.schemas import UploadResponse, DocumentListResponse, DeleteResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    """Carga y procesa un documento PDF/TXT/MD para indexación RAG."""
    # Validar extensión
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Extensión '{ext}' no soportada. Permitidas: {settings.ALLOWED_EXTENSIONS}",
        )

    # Validar tamaño
    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"El archivo supera el límite de {settings.MAX_FILE_SIZE_MB}MB.",
        )

    # Guardar en disco temporalmente
    save_path = Path(settings.UPLOAD_DIR) / file.filename
    with open(save_path, "wb") as f:
        f.write(content)

    try:
        doc_info = index_document(str(save_path), file.filename)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Error al procesar el documento: {str(e)}")

    return UploadResponse(
        document_id=doc_info.id,
        filename=doc_info.filename,
        num_chunks=doc_info.num_chunks,
        message=f"Documento indexado exitosamente en {doc_info.num_chunks} fragmentos.",
    )


@router.get("/", response_model=DocumentListResponse)
async def get_documents():
    """Lista todos los documentos indexados."""
    docs = list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.delete("/{document_id}", response_model=DeleteResponse)
async def remove_document(document_id: str):
    """Elimina un documento del índice vectorial."""
    success = delete_document(document_id)
    if not success:
        raise HTTPException(status_code=404, detail="Documento no encontrado.")
    return DeleteResponse(
        document_id=document_id,
        message="Documento eliminado del índice correctamente.",
    )
