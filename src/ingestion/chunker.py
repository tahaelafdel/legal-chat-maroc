"""
Découpage (chunking) des documents juridiques en chunks optimaux pour l'embedding.
"""

from typing import List, Dict
import tiktoken


class DocumentChunker:
    """Classe pour découper les documents en chunks pour l'embedding."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, model: str = "gpt-4"):
        """
        Args:
            chunk_size: Taille cible des chunks en tokens
            chunk_overlap: Nombre de tokens de chevauchement entre chunks
            model: Modèle utilisé pour le tokenizer
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.encoding_for_model(model)
    
    def count_tokens(self, text: str) -> int:
        """Compte le nombre de tokens dans un texte."""
        return len(self.encoding.encode(text))
    
    def split_text(self, text: str) -> List[str]:
        """Découpe le texte en chunks selon la taille et le chevauchement."""
        # D'abord, découper par paragraphes
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for paragraph in paragraphs:
            para_tokens = self.count_tokens(paragraph)
            
            # Si le paragraphe seul dépasse la taille max, le découper
            if para_tokens > self.chunk_size:
                # Sauvegarder le chunk actuel s'il n'est pas vide
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0
                
                # Découper le grand paragraphe en phrases
                sentences = [s.strip() for s in paragraph.split(". ") if s.strip()]
                for sentence in sentences:
                    sent_tokens = self.count_tokens(sentence)
                    if current_tokens + sent_tokens > self.chunk_size:
                        if current_chunk:
                            chunks.append("\n\n".join(current_chunk))
                            # Garder les dernières phrases pour le chevauchement
                            overlap_text = "\n\n".join(current_chunk[-3:]) if len(current_chunk) >= 3 else "\n\n".join(current_chunk)
                            current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                            current_tokens = self.count_tokens("\n\n".join(current_chunk))
                        else:
                            current_chunk = [sentence]
                            current_tokens = sent_tokens
                    else:
                        current_chunk.append(sentence)
                        current_tokens += sent_tokens
            else:
                # Vérifier si on peut ajouter ce paragraphe au chunk actuel
                if current_tokens + para_tokens > self.chunk_size:
                    if current_chunk:
                        chunks.append("\n\n".join(current_chunk))
                        # Chevauchement: garder les derniers paragraphes
                        overlap_paras = current_chunk[-2:] if len(current_chunk) >= 2 else current_chunk
                        current_chunk = overlap_paras + [paragraph]
                        current_tokens = self.count_tokens("\n\n".join(current_chunk))
                else:
                    current_chunk.append(paragraph)
                    current_tokens += para_tokens
        
        # Ajouter le dernier chunk s'il n'est pas vide
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
        
        return chunks
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        Découpe un document en chunks avec métadonnées.
        
        Args:
            document: Dictionnaire avec 'text' et 'metadata'
        
        Returns:
            Liste de chunks avec métadonnées
        """
        text = document["text"]
        source = document.get("source", document["metadata"].get("filename", "unknown"))
        
        chunks = self.split_text(text)
        
        chunked_documents = []
        for i, chunk_text in enumerate(chunks):
            chunk_doc = {
                "id": f"{source}_chunk_{i}",
                "text": chunk_text,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "source": source,
                "metadata": {
                    **document.get("metadata", {}),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "token_count": self.count_tokens(chunk_text)
                }
            }
            chunked_documents.append(chunk_doc)
        
        return chunked_documents
