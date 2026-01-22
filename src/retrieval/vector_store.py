"""
Gestion du stockage vectoriel avec ChromaDB.
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class VectorStore:
    """Classe pour gérer le stockage vectoriel avec ChromaDB."""
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None
    ):
        """
        Args:
            persist_directory: Chemin pour la persistance ChromaDB
            collection_name: Nom de la collection ChromaDB
        """
        self.persist_directory = persist_directory or os.getenv(
            "CHROMA_PERSIST_DIRECTORY",
            "./data/vector_db"
        )
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME",
            "legal_documents_maroc"
        )
        
        # Créer le dossier si nécessaire
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialiser ChromaDB
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Obtenir ou créer la collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Documents juridiques marocains"}
        )
    
    def add_documents(
        self,
        documents: List[Dict],
        embeddings: Optional[List[List[float]]] = None
    ):
        """
        Ajoute des documents à la base vectorielle.
        
        Args:
            documents: Liste de dictionnaires avec 'id', 'text', 'metadata'
            embeddings: Embeddings pré-calculés (optionnel)
        """
        ids = [doc["id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        
        if embeddings:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
        else:
            # ChromaDB calculera les embeddings automatiquement
            self.collection.add(
                ids=ids,
                documents=texts,
                metadatas=metadatas
            )
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        query_embeddings: Optional[List[float]] = None
    ) -> Dict:
        """
        Recherche dans la base vectorielle.
        
        Args:
            query: Texte de la requête
            n_results: Nombre de résultats à retourner
            query_embeddings: Embedding pré-calculé de la requête
        
        Returns:
            Dictionnaire avec 'ids', 'documents', 'metadatas', 'distances'
        """
        if query_embeddings:
            results = self.collection.query(
                query_embeddings=[query_embeddings],
                n_results=n_results
            )
        else:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
        
        return results
    
    def get_collection_info(self) -> Dict:
        """Retourne des informations sur la collection."""
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }
    
    def delete_collection(self):
        """Supprime la collection (attention: action destructive)."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )
