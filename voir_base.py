import streamlit as st
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("rapport_perso_arthur")

donnees = collection.get()

lignes = []
for i in range(len(donnees["ids"])):
    lignes.append({
        "id": donnees["ids"][i],
        "source": donnees["metadatas"][i]["source"],
        "page": donnees["metadatas"][i]["page"],
        "texte": donnees["documents"][i],
    })

st.title("Contenu de la base ChromaDB")
st.write("Nombre de chunks :", collection.count())
st.dataframe(lignes)