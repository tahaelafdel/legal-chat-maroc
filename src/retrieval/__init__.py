"""
Module de recherche vectorielle pour les documents juridiques.
"""

from .vector_store import VectorStore
from .retriever import DocumentRetriever

__all__ = ["VectorStore", "DocumentRetriever"]
