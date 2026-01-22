from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Configuration (Exactement comme ton test qui marche)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
llm = ChatOllama(model="mistral")

vectorstore = Chroma(
    persist_directory="./data/vector_db",
    embedding_function=embedding_model,
    collection_name="code_travail_db"
)

# 2. Création de l'application FastAPI
app = FastAPI(title="JuristeIA Maroc API")

# Modèle de données (Ce que l'utilisateur envoie)
class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def read_root():
    return {"status": "L'API est en ligne 🟢"}

@app.post("/chat")
def chat_endpoint(request: QuestionRequest):
    question = request.question
    print(f"📩 Question reçue : {question}")

    # A. Recherche
    docs = vectorstore.similarity_search(question, k=4)
    if not docs:
        raise HTTPException(status_code=404, detail="Aucun article pertinent trouvé.")

    # B. Construction du contexte
    context_text = "\n\n".join([d.page_content for d in docs])
    sources = [d.metadata.get('article', 'Inconnu') for d in docs]

    # C. Génération
    prompt = f"""Tu es un assistant juridique expert.
    Réponds à la question en te basant UNIQUEMENT sur le contexte suivant.
    Cite l'article correspondant.

    Contexte:
    {context_text}

    Question: {question}
    """
    
    reponse_llm = llm.invoke(prompt)

    # D. Réponse JSON pour le site web
    return {
        "response": reponse_llm.content,
        "sources": sources
    }

# Pour lancer : uvicorn src.backend.main:app --reload