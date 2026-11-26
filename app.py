import streamlit as st
from llm import SYSTEM_PROMPT_RAG
from rag import ask_rag
from rag import retrieve
import os

st.title("Mon assistant IA")
question = st.text_input("Votre question")


if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "system", "content":SYSTEM_PROMPT_RAG}]

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    answer=ask_rag(question)
    st.session_state["messages"].append({"role":"assistant","content":answer})
    st.write(answer)
    sources=retrieve(question)
    for x in (sources["metadatas"]):
        for y in x :
            st.write(f"Source : {os.path.basename(y['source'])} — page {y['page']}")
        

