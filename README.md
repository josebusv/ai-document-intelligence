<div align="center">

# 🧠 AI Document Intelligence

**Sistema RAG para análisis inteligente de documentos empresariales**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=flat-square&logo=chainlink&logoColor=white)](https://langchain.com)
[![Ollama](https://img.shields.io/badge/Ollama-Llama3.2-black?style=flat-square)](https://ollama.ai)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6B35?style=flat-square)](https://trychroma.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Carga PDFs y hazles preguntas en lenguaje natural.
El sistema encuentra los fragmentos relevantes y genera respuestas **citando las fuentes exactas** — 100% local, sin API keys, sin costos.

[Demo](#demo) · [Arquitectura](#arquitectura) · [Inicio rápido](#inicio-rápido) · [API Reference](#api-reference)

</div>

---

## ¿Qué resuelve?

Analizar documentos grandes manualmente (contratos, manuales, reportes) es lento y propenso a errores. Este sistema permite:

- Cargar cualquier PDF y preguntarle en lenguaje natural
- Obtener respuestas precisas con citas de página
- Buscar en un documento específico o en toda la base de conocimiento
- Correr completamente **offline** con modelos locales vía Ollama

---

## Demo

> Pregunta: *"¿Qué critica el autor sobre el individualismo?"*

```
Respuesta: El autor argumenta que el individualismo moderno ha
derivado en una desconexión de los valores colectivos, citando
específicamente la incapacidad de las instituciones para...

📎 4 fuentes  ▾
  📄 documento.pdf · p.12  →  "...el individualismo, en su versión..."
  📄 documento.pdf · p.34  →  "...la crítica moral se centra en..."
```

---

## Arquitectura

```
┌──────────────────────────────────────────────────────────────┐
│                    Frontend (Nginx · puerto 3000)             │
│          Chat UI · Drag & Drop · Source Citations             │
└───────────────────────────┬──────────────────────────────────┘
                            │ REST / JSON
┌───────────────────────────▼──────────────────────────────────┐
│                   Backend FastAPI (puerto 8000)               │
│                                                               │
│  POST /api/v1/documents/upload   ←── PyMuPDF loader           │
│  GET  /api/v1/documents/         ←── Document registry        │
│  POST /api/v1/chat/              ←── RAG pipeline             │
└──────────────┬────────────────────────────┬──────────────────┘
               │ LangChain                  │ LangChain
    ┌──────────▼──────────┐     ┌──────────▼──────────────────┐
    │  ChromaDB           │     │  Ollama (puerto 11434)       │
    │  Vector Store       │     │  LLM:    llama3.2            │
    │  Persist en disco   │     │  Embed:  nomic-embed-text    │
    └─────────────────────┘     └─────────────────────────────┘
```

### RAG Pipeline

```
Documento PDF
     │
     ▼ PyMuPDFLoader
 Páginas raw
     │
     ▼ RecursiveCharacterTextSplitter (1000 chars · 200 overlap)
 Chunks de texto
     │
     ▼ OllamaEmbeddings (nomic-embed-text · 768 dims)
 Vectores
     │
     ▼ ChromaDB.add_documents()
 Índice persistido
          │
          │  Query del usuario
          ▼
     Similarity Search / MMR (top-k chunks)
          │
          ▼ RetrievalQA + PromptTemplate
     Ollama llama3.2 → Respuesta + Fuentes
```

---

## Stack

| Capa | Tecnología | Rol |
|------|-----------|-----|
| **API** | FastAPI 0.115 | REST endpoints, validación, docs automáticas |
| **RAG** | LangChain 0.3 | Orchestration: load → split → embed → retrieve → generate |
| **LLM** | Ollama / Llama 3.2 | Generación de respuestas (100% local) |
| **Embeddings** | nomic-embed-text | Vectorización de chunks (768 dims) |
| **Vector DB** | ChromaDB | Almacenamiento y búsqueda semántica |
| **PDF Parsing** | PyMuPDF | Extracción robusta de texto con números de página |
| **Frontend** | Vanilla JS + CSS | Chat UI, drag & drop, citas de fuentes |
| **Infra** | Docker Compose | Orquestación de 3 servicios (ollama + backend + frontend) |

---

## Inicio rápido

### Prerequisitos
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) corriendo
- ~8 GB RAM disponibles (para el modelo LLM)
- ~4 GB de disco (modelos de Ollama)

### 1. Clonar
```bash
git clone https://github.com/josebusv/ai-document-intelligence.git
cd ai-document-intelligence
cp .env.example .env
```

### 2. Levantar
```bash
docker-compose up -d
```

La primera ejecución descarga los modelos de Ollama (~2.3 GB). Monitorea con:
```bash
docker-compose logs -f ollama-setup
# Espera: "✅ Modelos descargados correctamente"
```

### 3. Abrir

| | URL |
|--|--|
| 🖥 Chat UI | http://localhost:3000 |
| 📚 Swagger / API Docs | http://localhost:8000/docs |
| ❤️ Health Check | http://localhost:8000/health |

### 4. Usar
1. Arrastra un PDF al panel izquierdo
2. Espera la confirmación de indexación
3. Escribe tu pregunta en el chat
4. Expande "fuentes" para ver los fragmentos que usó el LLM

---

## API Reference

### Subir documento
```http
POST /api/v1/documents/upload
Content-Type: multipart/form-data

file: contrato.pdf
```
```json
{
  "document_id": "a3f8c1-x9k2",
  "filename": "contrato.pdf",
  "num_chunks": 47,
  "message": "Documento indexado exitosamente en 47 fragmentos."
}
```

### Consultar
```http
POST /api/v1/chat/
Content-Type: application/json

{
  "question": "¿Cuáles son los términos de pago?",
  "document_id": null
}
```
```json
{
  "answer": "Los términos de pago establecen 30 días netos...",
  "sources": [
    {
      "document_id": "a3f8c1-x9k2",
      "filename": "contrato.pdf",
      "page": 5,
      "content": "...el pago deberá realizarse en un plazo máximo de 30 días..."
    }
  ],
  "model_used": "llama3.2"
}
```

### Health check
```http
GET /health
```
```json
{
  "status": "ok",
  "ollama_connected": true,
  "llm_model": "llama3.2",
  "embed_model": "nomic-embed-text",
  "documents_indexed": 3
}
```

---

## Configuración

Edita `.env` para personalizar:

```env
# Modelo LLM (opciones: llama3.2, mistral, llama3.1, phi3)
OLLAMA_LLM_MODEL=llama3.2

# Modelo de embeddings
OLLAMA_EMBED_MODEL=nomic-embed-text

# Tamaño de chunks (caracteres)
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Chunks a recuperar por consulta
RETRIEVER_K=4
```

### Cambiar modelo
```bash
# Ver modelos disponibles
docker exec ai-doc-ollama ollama list

# Descargar un modelo alternativo
docker exec ai-doc-ollama ollama pull mistral

# Actualizar .env y reiniciar
OLLAMA_LLM_MODEL=mistral
docker-compose restart backend
```

---

## Desarrollo local (sin Docker)

```bash
# 1. Instalar Ollama: https://ollama.ai
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Backend
cd backend
pip install -r requirements.txt

# Ajustar .env para desarrollo local
OLLAMA_BASE_URL=http://localhost:11434
CHROMA_PERSIST_DIR=./data/chroma
UPLOAD_DIR=./data/uploads

uvicorn app.main:app --reload --port 8000

# 3. Frontend — abrir directamente en el navegador
open frontend/index.html
```

---

## Estructura del proyecto

```
ai-document-intelligence/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app · CORS · health endpoint
│   │   ├── api/routes/
│   │   │   ├── documents.py     # Upload · list · delete
│   │   │   └── chat.py          # RAG query
│   │   ├── core/
│   │   │   ├── config.py        # Settings (pydantic-settings)
│   │   │   └── rag.py           # Motor RAG: index · query · delete
│   │   └── models/
│   │       └── schemas.py       # Pydantic request/response models
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── index.html               # Chat UI (vanilla JS · sin build step)
├── docker-compose.yml           # Orquestación: ollama + backend + frontend
├── nginx.conf                   # Reverse proxy frontend → backend
├── .env.example
└── README.md
```

---

## Roadmap

- [ ] Soporte para DOCX y archivos de texto plano
- [ ] Streaming de respuestas (SSE)
- [ ] Historial de conversaciones persistente
- [ ] Modo multi-usuario con autenticación
- [ ] Exportar respuestas como PDF
- [ ] Integración OpenAI como proveedor alternativo

---

## Autor

<table>
  <tr>
    <td align="center">
      <strong>José Luis Bustos Valencia</strong><br/>
      Development Lead &amp; AI Engineer<br/>
      Bogotá, Colombia<br/><br/>
      <a href="https://josebusv.github.io">🌐 Portafolio</a> ·
      <a href="https://www.linkedin.com/in/jose-luis-bustos-valencia/">💼 LinkedIn</a> ·
      <a href="https://github.com/josebusv">⌨️ GitHub</a>
    </td>
  </tr>
</table>

---

<div align="center">
  <sub>Parte del portafolio de proyectos de IA y arquitectura de software · 2026</sub>
</div>
