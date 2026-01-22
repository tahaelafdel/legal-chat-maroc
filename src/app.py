"""
API Backend FastAPI pour le chat juridique marocain.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from dotenv import load_dotenv
from openai import OpenAI

from src.retrieval.retriever import DocumentRetriever
from src.retrieval.vector_store import VectorStore

load_dotenv()

app = FastAPI(
    title="Legal Chat Maroc API",
    description="API pour le chat juridique marocain avec RAG",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # À restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialisation des composants
vector_store = VectorStore()
retriever = DocumentRetriever(vector_store=vector_store)

# Modèles Pydantic
class ChatRequest(BaseModel):
    query: str
    n_results: Optional[int] = 5
    min_score: Optional[float] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    query: str

class DocumentInfo(BaseModel):
    id: str
    text: str
    metadata: dict
    score: Optional[float] = None

class SearchResponse(BaseModel):
    documents: List[DocumentInfo]
    query: str


@app.get("/")
async def root():
    """Endpoint de santé."""
    return {
        "message": "Legal Chat Maroc API",
        "status": "running",
        "collection_info": vector_store.get_collection_info()
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Endpoint principal pour le chat avec RAG.
    Récupère les documents pertinents et génère une réponse avec GPT.
    """
    try:
        # Récupérer les documents pertinents
        retrieved_docs = retriever.retrieve(
            query=request.query,
            n_results=request.n_results or 5,
            min_score=request.min_score
        )
        
        if not retrieved_docs:
            raise HTTPException(
                status_code=404,
                detail="Aucun document pertinent trouvé pour cette requête."
            )
        
        # Construire le contexte à partir des documents récupérés
        context = "\n\n".join([
            f"[Document {i+1} - {doc['metadata'].get('source', 'unknown')}]\n{doc['text']}"
            for i, doc in enumerate(retrieved_docs)
        ])
        
        # Générer la réponse avec GPT
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
        
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="OPENAI_API_KEY non configurée"
            )
        
        client = OpenAI(api_key=api_key)
        
        system_prompt = """Tu es un assistant juridique spécialisé dans le droit marocain.
Tu réponds aux questions en te basant uniquement sur les documents juridiques fournis.
Si l'information n'est pas dans les documents, dis-le clairement.
Réponds en français de manière claire et professionnelle."""

        user_prompt = f"""Documents juridiques pertinents:
{context}

Question de l'utilisateur: {request.query}

Réponds à la question en te basant sur les documents fournis. Cite les sources quand c'est pertinent."""

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        
        answer = response.choices[0].message.content
        
        # Formater les sources
        sources = [
            {
                "id": doc["id"],
                "source": doc["metadata"].get("source", "unknown"),
                "chunk_index": doc["metadata"].get("chunk_index"),
                "score": doc["score"],
                "preview": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"]
            }
            for doc in retrieved_docs
        ]
        
        return ChatResponse(
            answer=answer,
            sources=sources,
            query=request.query
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: ChatRequest):
    """
    Endpoint pour rechercher des documents sans générer de réponse GPT.
    Utile pour le débogage et l'exploration.
    """
    try:
        retrieved_docs = retriever.retrieve(
            query=request.query,
            n_results=request.n_results or 5,
            min_score=request.min_score
        )
        
        documents = [
            DocumentInfo(
                id=doc["id"],
                text=doc["text"],
                metadata=doc["metadata"],
                score=doc["score"]
            )
            for doc in retrieved_docs
        ]
        
        return SearchResponse(
            documents=documents,
            query=request.query
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collection/info")
async def collection_info():
    """Retourne des informations sur la collection vectorielle."""
    return vector_store.get_collection_info()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
