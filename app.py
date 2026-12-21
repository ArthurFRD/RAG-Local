import streamlit as st
from rag import ask_rag
from rag import DISTANCE_MAX
import os

st.title("Mon assistant IA")

# réglages dans la barre latérale
k=st.sidebar.slider("k : chunks récupérés dans la base",1,20,10)
n=st.sidebar.slider("n : chunks envoyés au LLM",1,10,3)
distance_max=st.sidebar.slider("Distance maximale",0.0,1.0,DISTANCE_MAX,0.05)
avec_reranking=st.sidebar.checkbox("Re-ranking (distance + mots communs)",value=True)

question = st.text_input("Votre question")


# même question avec les mêmes réglages : on réutilise la réponse au lieu de rappeler le LLM
@st.cache_data(show_spinner=False)
def ask_rag_en_cache(question,k,n,distance_max,avec_reranking):
    return ask_rag(question,k,n,distance_max,avec_reranking)


if question:
    with st.spinner("Recherche des passages et génération de la réponse..."):
        answer,candidats=ask_rag_en_cache(question,k,n,distance_max,avec_reranking)
    st.write(answer)

    deja_affichees=[]
    for c in candidats:
        if c["envoye"]:
            source=f"Source : {os.path.basename(c['source'])} — page {c['page']}"
            if source not in deja_affichees:
                st.write(source)
                deja_affichees.append(source)

    with st.expander("Détail des chunks récupérés"):
        st.caption(f"Distance cosinus : plus elle est petite, plus le chunk est proche de la question. Au-delà de {distance_max:.2f}, il n'est pas envoyé au LLM.")
        lignes=[]
        for c in candidats:
            lignes.append({
                "envoyé au LLM": "✅" if c["envoye"] else "",
                "source": os.path.basename(c["source"]),
                "page": c["page"],
                "distance": round(c["distance"],3),
                "score lexical": round(c["lexical"],2),
                "score final": round(c["score"],3),
                "extrait": c["texte"][:200]+"...",
            })
        st.dataframe(lignes,hide_index=True)
