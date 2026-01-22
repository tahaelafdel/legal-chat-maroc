"""
Module d'ingestion des documents juridiques marocains.
Gère le découpage (chunking) et le nettoyage des PDFs.
"""

from .pdf_processor import PDFProcessor
from .chunker import DocumentChunker

__all__ = ["PDFProcessor", "DocumentChunker"]
