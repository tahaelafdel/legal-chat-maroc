import json
import os
import shutil
from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings # <--- Nouveau moteur
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def ingest_data():
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    JSON_PATH = BASE_DIR / "data" / "processed" / "code_travail.json"
    DB_PATH = BASE_DIR / "data" / "vector_db"

    # 1. Nettoyage (On repart à zéro)
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        print("🧹 Ancienne base supprimée.")

    # 2. Chargement
    print("⚙️ Chargement du JSON...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    raw_documents = []
    for item in data:
        # PLUS BESOIN DE PRÉFIXE "search_document" !
        # On garde le texte pur, c'est plus simple.
        doc = Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        raw_documents.append(doc)

    # 3. Découpage
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, # Un peu plus petit pour être précis
        chunk_overlap=100
    )
    documents = text_splitter.split_documents(raw_documents)
    print(f"🧩 {len(documents)} morceaux prêts à être vectorisés.")

    # 4. Ingestion avec le NOUVEAU MODÈLE
    print("🧠 Téléchargement du modèle Multilingue (HuggingFace)...")
    # Ce modèle est excellent pour le Français
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    print("🚀 Création de la base de données...")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(DB_PATH),
        collection_name="code_travail_db"
    )
    
    print("✅ Ingestion terminée ! La mémoire est réparée.")

if __name__ == "__main__":
    ingest_data()