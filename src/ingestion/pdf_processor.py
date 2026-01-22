import json
import re
from pypdf import PdfReader
from pathlib import Path

def extract_articles_from_pdf(pdf_path, output_json_path):
    print(f"📖 Lecture du fichier : {pdf_path}")
    
    # 1. Extraction brute
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    # 2. Nettoyage et Découpage par Regex
    # On cherche "Article" suivi d'un numéro (ex: "Article 32")
    pattern = r"(Article\s+\d+\s?[:\.]?)"
    splits = re.split(pattern, full_text)
    
    articles = []
    
    # On parcourt les morceaux (on saute de 2 en 2 car split garde le séparateur)
    for i in range(1, len(splits)-1, 2):
        article_num = splits[i].strip()       # "Article 1"
        article_content = splits[i+1].strip() # Le texte de loi
        
        # Petit nettoyage du texte (enlever les sauts de ligne inutiles)
        clean_content = article_content.replace('\n', ' ').replace('  ', ' ')

        article_obj = {
            "id": article_num.replace(" ", "_").lower().replace(":", "").replace(".", ""),
            "metadata": {
                "source": "Code du Travail",
                "article": article_num
            },
            "page_content": f"{article_num} : {clean_content}" # Format optimisé pour le RAG
        }
        articles.append(article_obj)

    print(f"✅ Extraction terminée : {len(articles)} articles trouvés.")
    
    # 3. Sauvegarde
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    print(f"💾 Sauvegardé dans : {output_json_path}")

if __name__ == "__main__":
    # Définition des chemins
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    PDF_PATH = BASE_DIR / "data" / "raw" / "code_travail.pdf"
    JSON_PATH = BASE_DIR / "data" / "processed" / "code_travail.json"
    
    # Création du dossier si besoin
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    extract_articles_from_pdf(PDF_PATH, JSON_PATH)