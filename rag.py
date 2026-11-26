from pypdf import PdfReader
from ollama import embed
import chromadb
import os
from llm import SYSTEM_PROMPT_RAG,ask_llm

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="rapport_perso_arthur")

def extract_text_from_pdf(pdf_path):
    reader=PdfReader(pdf_path)
    resultat=[]
    
    for i in range(len(reader.pages)):
        resultat.append({"pages":i+1 ,"text": " ".join(reader.pages[i].extract_text().split()),"source":pdf_path})
    
    return resultat
    



def split_text(text, chunk_size=1000, chunk_overlap=100):
    chunks=[]
    partition=list(range(0,len(text),chunk_size-chunk_overlap))
    for x in partition:
            
            chunks.append(text[x:x+(chunk_size)])
    
    return chunks
        



    
def create_embedding(chunk):
    response = embed(model="bge-m3",input=chunk)
    return response["embeddings"][0]



def add_chunk(chunk_id, text, embedding, metadata):
    
    collection.add(
    ids=[chunk_id],
    documents=[text],
    embeddings=[embedding],
    metadatas=[metadata]
    )
                            


def index_pdf(pdf_path):
    texte= extract_text_from_pdf(pdf_path)
    for i in range(len(texte)):
        
        chunk=split_text(texte[i]["text"])
        for j in range(len(chunk)):
            fiche=[]
            fiche.append({"chunk_id":pdf_path +"_p" +str(i)+"_c"+str(j),"texte":chunk[j],"embeddings":create_embedding(chunk[j]),"metadata":{"page":texte[i]["pages"],"source":pdf_path}})
            add_chunk(fiche[0]["chunk_id"],fiche[0]["texte"],fiche[0]["embeddings"],fiche[0]["metadata"])


def index_documents():
    for nom in os.listdir("documents"):
        if nom.endswith(".pdf"):
            index_pdf(os.path.join("documents", nom))



def load_vector_db():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="rapport_perso_arthur")
    return collection


def retrieve(question,k=3):
    query_embedding=create_embedding(question)
    results = collection.query(query_embeddings=[query_embedding],n_results=k,include=["documents","metadatas","distances"])
    return results



def build_context(results):
    contexte = ""
    for i in range(len(results["documents"][0])):
        texte = results["documents"][0][i]
        source = os.path.basename(results["metadatas"][0][i]["source"])
        page = results["metadatas"][0][i]["page"]
        contexte += f"[Source : {source} — page {page}]\n{texte}\n\n"
    return contexte

def build_rag_prompt(question, context):
    
    contexte_rag=  SYSTEM_PROMPT_RAG + "\n\nCONTEXTE :\n"+ context + "\n\nQUESTION :\n"+question 
    return contexte_rag


def ask_rag(question,k=3):
    k_plus_proches=retrieve(question,k)
    contexte=build_context(k_plus_proches)
    rag_prompt=build_rag_prompt(question,contexte)
    print(rag_prompt)
    answer=ask_llm([{"role":"user","content":rag_prompt}])
    
    return answer









if __name__ == "__main__":
    
    
    question=retrieve("c'est quoi le projet que Arthur à mené en autodidacte en 2026 à l'ensgsi",k=3)
    contexte=build_context(question)
    rag_prompt=build_rag_prompt("c'est quoi le projet que Arthur à mené en autodidacte en 2026 à l'ensgsi",contexte)
    answer=ask_llm([{"role":"user","content":rag_prompt}])
    print(answer)


    

    
    


