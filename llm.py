from ollama import chat


SYSTEM_PROMPT_RAG = """Tu es un assistant qui répond aux questions à partir d'extraits de documents.

Les documents sont des rapports écrits par Arthur Ferrand, à la première personne : dans les extraits, "je" et "mon" désignent Arthur. Si on te pose une question sur Arthur ou à la première personne, cherche la réponse dans ce qu'il écrit sur lui-même.

Règles :
1. Réponds en t'appuyant sur les extraits de la partie CONTEXTE. Tu peux reformuler et faire une synthèse de plusieurs extraits.
2. Si la question ne correspond pas exactement au texte, mais qu'un extrait traite clairement du même sujet, réponds à partir de cet extrait.
3. Si aucun extrait ne parle du sujet de la question, réponds uniquement : "Cette information n'est pas dans les documents."
4. N'ajoute aucune information qui ne vient pas du CONTEXTE.
5. Réponds en français, en quelques phrases.
    """

def ask_llm(L):
    
    response = chat(model="llama3.2:3b",messages= L)
  
    return response["message"]["content"]


if __name__ == "__main__":
    reponse=ask_llm([{"role": "user", "content":"c est quoi un graphique"}])

