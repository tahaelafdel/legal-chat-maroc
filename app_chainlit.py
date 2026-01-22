import chainlit as cl
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Chargement du Moteur
print("🧠 Chargement du modèle...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
llm = ChatOllama(model="mistral")

# Connexion à la base de données
vectorstore = Chroma(
    persist_directory="./data/vector_db",
    embedding_function=embedding_model,
    collection_name="code_travail_db"
)

@cl.on_chat_start
async def start():
    await cl.Message(content="👋 Bonjour ! Je suis JuristeIA. Pose-moi une question sur le Code du Travail marocain.").send()

@cl.on_message
async def main(message: cl.Message):
    question = message.content
    
    # 2. Recherche (Retrieval)
    docs = await cl.make_async(vectorstore.similarity_search)(question, k=4)
    
 # 3. Préparation des Sources (Avec DÉ-DOUBLONNAGE)
    source_elements = []
    context_text = ""
    seen_sources = set() # Pour garder en mémoire ce qu'on a déjà vu
    
    for doc in docs:
        source_name = doc.metadata.get('article', 'Source Inconnue')
        
        # On ajoute TOUT le texte au contexte pour que l'IA sache tout
        context_text += f"{source_name}: {doc.page_content}\n\n"
        
        # ASTUCE : Si on a déjà créé un bouton pour cet article, on ne le refait pas !
        if source_name in seen_sources:
            continue
        
        seen_sources.add(source_name)
        
        # Création de l'élément cliquable unique
        source_elements.append(
            cl.Text(name=source_name, content=doc.page_content, display="side")
        )

    # 4. Prompt Sécurisé (Anti-Hallucination)
    prompt = f"""Tu es un assistant juridique expert en DROIT MAROCAIN (Code du Travail).
    Ta mission est de répondre aux questions en utilisant UNIQUEMENT le contexte fourni ci-dessous.
    
    RÈGLES DE SÉCURITÉ :
    1. Si la question mentionne un autre pays (France, etc.), dis : "Je ne connais que le droit marocain."
    2. Cite toujours le numéro de l'article utilisé.
    3. Si la réponse n'est pas dans le contexte, dis "Je ne trouve pas l'information".
    
    Contexte :
    {context_text}
    
    Question : {question}
    """
    
    # 5. Envoi du message AVEC les sources
    # L'argument 'elements' est indispensable pour avoir les boutons cliquables !
    msg = cl.Message(content="", elements=source_elements)
    
    # Streaming de la réponse
    async for chunk in llm.astream(prompt):
        await msg.stream_token(chunk.content)
    
    await msg.send()