from ollama import chat


PAS_DE_REPONSE = "Cette information n'est pas dans les documents."

SYSTEM_PROMPT_RAG = """Tu es un assistant qui répond aux questions à partir d'extraits de documents.

Les documents sont écrits à la première personne par la personne qui te pose les questions : "je" et "mon", dans les extraits comme dans la question, désignent cette même personne.

Règles :
1. Réponds en t'appuyant sur les extraits de la partie CONTEXTE. Tu peux reformuler et faire une synthèse de plusieurs extraits.
2. Si la question ne correspond pas exactement au texte, mais qu'un extrait traite clairement du même sujet, réponds à partir de cet extrait.
3. Si aucun extrait ne parle du sujet de la question, réponds uniquement : "Cette information n'est pas dans les documents."
4. N'ajoute aucune information qui ne vient pas du CONTEXTE.
5. Réponds en français, en quelques phrases."""

def ask_llm(L):

    # temperature 0 : la même question donne toujours la même réponse
    response = chat(model="llama3.2:3b",messages= L,options={"temperature":0})

    return response["message"]["content"]
