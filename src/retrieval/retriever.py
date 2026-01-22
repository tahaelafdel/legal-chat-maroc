"""
Retriever avec embeddings OpenAI pour la recherche sémantique.
"""

from typing import List, Dict, Optional
from openai import OpenAI
import os
from dotenv import load_dotenv
from .vector_store import VectorStore

load_dotenv()


class DocumentRetriever:
    """Classe pour récupérer des documents pertinents via recherche vectorielle."""
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_model: Optional[str] = None,
        api_key: Optional[str] = None
    ):
        """
        Args:
            vector_store: Instance de VectorStore
            embedding_model: Modèle d'embedding OpenAI
            api_key: Clé API OpenAI
        """
        self.embedding_model = embedding_model or os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-large"
        )
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY doit être définie dans .env")
        
        self.client = OpenAI(api_key=api_key)
        self.vector_store = vector_store or VectorStore()
    
    def get_embedding(self, text: str) -> List[float]:
        """Génère l'embedding d'un texte."""
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding
    
    def add_documents(self, documents: List[Dict]):
        """
        Ajoute des documents avec leurs embeddings.
        
        Args:
            documents: Liste de dictionnaires avec 'id', 'text', 'metadata'
        """
        print(f"Génération des embeddings pour {len(documents)} documents...")
        
        embeddings = []
        for i, doc in enumerate(documents):
            if (i + 1) % 10 == 0:
                print(f"  Traitement: {i + 1}/{len(documents)}")
            embedding = self.get_embedding(doc["text"])
            embeddings.append(embedding)
        
        print("Ajout des documents à ChromaDB...")
        self.vector_store.add_documents(documents, embeddings)
        print("✓ Documents ajoutés avec succès!")
    
    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        min_score: Optional[float] = None
    ) -> List[Dict]:
        """
        Récupère les documents les plus pertinents pour une requête.
        
        Args:
            query: Texte de la requête
            n_results: Nombre de résultats à retourner
            min_score: Score minimum (distance) pour filtrer les résultats
        
        Returns:
            Liste de dictionnaires avec 'text', 'metadata', 'score'
        """
        # Générer l'embedding de la requête
        query_embedding = self.get_embedding(query)
        
        # Rechercher dans la base vectorielle
        results = self.vector_store.search(
            query=query,
            n_results=n_results,
            query_embeddings=query_embedding
        )
        
        # Formater les résultats
        retrieved_docs = []
        for i in range(len(results["ids"][0])):
            doc = {
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i] if results["distances"] else None,  # Convertir distance en score
                "id": results["ids"][0][i]
            }
            
            # Filtrer par score minimum si spécifié
            if min_score is None or doc["score"] >= min_score:
                retrieved_docs.append(doc)
        
        return retrieved_docs
