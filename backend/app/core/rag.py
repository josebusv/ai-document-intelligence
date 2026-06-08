"""
RAG Engine — Retrieval-Augmented Generation
Gestiona indexación de documentos y consultas con LangChain + ChromaDB + Ollama
"""
import uuid
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from app.core.config import settings
from app.models.schemas import DocumentInfo, SourceChunk

# Almacén en memoria de metadatos (en producción iría a una DB)
_document_registry: dict[str, DocumentInfo] = {}


def _get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_EMBED_MODEL,
    )


def _get_vectorstore(collection_name: Optional[str] = None) -> Chroma:
    return Chroma(
        collection_name=collection_name or settings.CHROMA_COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )


def _get_llm() -> OllamaLLM:
    return OllamaLLM(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_LLM_MODEL,
        temperature=0.1,
    )


def _load_document(file_path: str) -> list:
    """Carga un documento según su extensión. Usa PyMuPDF para PDFs (más robusto que pypdf)."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Extensión no soportada: {ext}")
    return loader.load()


def index_document(file_path: str, filename: str) -> DocumentInfo:
    """
    Procesa un archivo: carga → divide en chunks → genera embeddings → almacena en ChromaDB.
    Retorna info del documento indexado.
    """
    doc_id = hashlib.md5(filename.encode()).hexdigest()[:12] + "-" + uuid.uuid4().hex[:6]

    # Cargar documento
    raw_docs = _load_document(file_path)

    # Dividir en chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    # Enriquecer metadata de cada chunk
    for chunk in chunks:
        chunk.metadata["document_id"] = doc_id
        chunk.metadata["filename"] = filename

    # Almacenar en ChromaDB
    vectorstore = _get_vectorstore()
    vectorstore.add_documents(chunks)

    # Registrar documento
    file_size = Path(file_path).stat().st_size
    doc_info = DocumentInfo(
        id=doc_id,
        filename=filename,
        size_bytes=file_size,
        num_chunks=len(chunks),
        uploaded_at=datetime.utcnow(),
        status="ready",
    )
    _document_registry[doc_id] = doc_info

    return doc_info


def list_documents() -> list[DocumentInfo]:
    return list(_document_registry.values())


def delete_document(document_id: str) -> bool:
    """Elimina un documento del vectorstore y del registro."""
    if document_id not in _document_registry:
        return False

    vectorstore = _get_vectorstore()
    # Obtener IDs de chunks del documento y eliminarlos
    results = vectorstore.get(where={"document_id": document_id})
    if results and results.get("ids"):
        vectorstore.delete(ids=results["ids"])

    del _document_registry[document_id]
    return True


def query(question: str, document_id: Optional[str] = None) -> tuple[str, list[SourceChunk]]:
    """
    Ejecuta una consulta RAG:
    1. Busca chunks relevantes en ChromaDB
    2. Construye contexto
    3. Genera respuesta con Ollama
    Retorna (respuesta, fuentes).
    """
    vectorstore = _get_vectorstore()

    # Para preguntas de resumen, recuperar más chunks y distribuidos
    question_lower = question.lower()
    is_summary_request = any(w in question_lower for w in ["resumen", "resume", "resumir", "summary", "de qué trata", "de que trata", "tema", "sobre qué", "sobre que"])

    k = settings.RETRIEVER_K * 3 if is_summary_request else settings.RETRIEVER_K
    search_kwargs: dict = {"k": k}
    if document_id:
        search_kwargs["filter"] = {"document_id": document_id}

    retriever = vectorstore.as_retriever(search_type="mmr" if is_summary_request else "similarity", search_kwargs=search_kwargs)

    prompt_template = """Eres un asistente experto en análisis de documentos.
Tu tarea es responder la pregunta del usuario basándote en el contexto proporcionado.

Instrucciones:
- Usa el contexto para construir tu respuesta. Si es una solicitud de resumen, sintetiza los fragmentos disponibles.
- Si el contexto no contiene información suficiente para responder con precisión, indícalo brevemente y responde con lo que sí tienes.
- Responde siempre en español, de forma clara y bien estructurada.
- No inventes información que no esté en el contexto.

Contexto extraído del documento:
{context}

Pregunta: {question}

Respuesta:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    # Cadena RAG
    qa_chain = RetrievalQA.from_chain_type(
        llm=_get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )

    result = qa_chain.invoke({"query": question})
    answer = result["result"].strip()
    source_docs = result.get("source_documents", [])

    # Construir lista de fuentes únicas
    seen = set()
    sources: list[SourceChunk] = []
    for doc in source_docs:
        meta = doc.metadata
        doc_id = meta.get("document_id", "unknown")
        # Evitar duplicados del mismo chunk
        chunk_key = (doc_id, doc.page_content[:80])
        if chunk_key in seen:
            continue
        seen.add(chunk_key)
        sources.append(SourceChunk(
            document_id=doc_id,
            filename=meta.get("filename", "desconocido"),
            page=meta.get("page"),
            content=doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""),
        ))

    return answer, sources


def check_ollama_connection() -> bool:
    """Verifica que Ollama esté disponible."""
    import httpx
    try:
        resp = httpx.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        return resp.status_code == 200
    except Exception:
        return False


def get_indexed_document_count() -> int:
    return len(_document_registry)
