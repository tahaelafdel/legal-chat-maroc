# Legal Chat Maroc 🇲🇦

Application de chat juridique pour le droit marocain utilisant RAG (Retrieval-Augmented Generation) avec FastAPI, ChromaDB et OpenAI.

## Structure du projet

```
legal-chat-maroc/
├── data/
│   ├── raw/              # Les PDFs originaux (ex: Code_Travail.pdf)
│   ├── processed/        # Les JSONs propres prêts à être ingérés
│   └── vector_db/        # Le stockage local de ChromaDB (à ne pas git push !)
├── src/
│   ├── ingestion/        # Scripts pour découper (chunking) et nettoyer les lois
│   ├── retrieval/        # Logique de recherche vectorielle
│   └── app.py            # API Backend (FastAPI)
├── .env                  # TES CLÉS API (OpenAI, Azure, etc.) -> .gitignore !
├── requirements.txt      # Dépendances Python
└── docker-compose.yml    # Pour lancer l'app + la DB
```

## Installation

1. **Cloner le projet** (ou créer la structure)

2. **Installer les dépendances**:
```bash
pip install -r requirements.txt
```

3. **Configurer les variables d'environnement**:
```bash
cp .env.example .env
# Éditer .env et ajouter votre clé API OpenAI
```

## Utilisation

### 1. Ingestion des documents

Placez vos PDFs dans `data/raw/`, puis exécutez le script d'ingestion:

```python
from src.ingestion.pdf_processor import PDFProcessor
from src.ingestion.chunker import DocumentChunker
from src.retrieval.retriever import DocumentRetriever

# Traiter les PDFs
processor = PDFProcessor()
documents = processor.process_all_pdfs()

# Découper en chunks
chunker = DocumentChunker()
chunked_docs = []
for doc in documents:
    chunks = chunker.chunk_document(doc)
    chunked_docs.extend(chunks)

# Ajouter à la base vectorielle
retriever = DocumentRetriever()
retriever.add_documents(chunked_docs)
```

### 2. Lancer l'API

```bash
# Avec uvicorn directement
uvicorn src.app:app --reload

# Ou avec Docker Compose
docker-compose up
```

L'API sera disponible sur `http://localhost:8000`

### 3. Utiliser l'API

**Chat avec RAG:**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "Quelles sont les conditions de licenciement au Maroc?"}'
```

**Recherche de documents:**
```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "licenciement", "n_results": 3}'
```

**Documentation interactive:**
Visitez `http://localhost:8000/docs` pour la documentation Swagger.

## Configuration

### Variables d'environnement (.env)

- `OPENAI_API_KEY`: Votre clé API OpenAI (requis)
- `OPENAI_MODEL`: Modèle GPT à utiliser (défaut: gpt-4-turbo-preview)
- `OPENAI_EMBEDDING_MODEL`: Modèle d'embedding (défaut: text-embedding-3-large)
- `CHROMA_PERSIST_DIRECTORY`: Chemin de stockage ChromaDB
- `CHROMA_COLLECTION_NAME`: Nom de la collection

## Développement

### Structure des modules

- **ingestion/**: Traitement des PDFs et chunking
- **retrieval/**: Recherche vectorielle avec ChromaDB et OpenAI
- **app.py**: API FastAPI avec endpoints `/chat` et `/search`

### Tests

À venir...

## Licence

MIT
