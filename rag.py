from pypdf import PdfReader
from ollama import embed
import chromadb
import os
import re
import unicodedata
from llm import SYSTEM_PROMPT_RAG,ask_llm,PAS_DE_REPONSE

# Réglages
MODELE_EMBEDDING = "bge-m3"   # multilingue : nomic-embed-text trouvait mal les passages en français
TAILLE_MIN_CHUNK = 300        # plus court : page de garde, bout de phrase isolé
PROPORTION_MIN_LETTRES = 0.5  # moins de lettres : sommaire avec des pointillés
DISTANCE_MAX = 0.45           # au-delà, le chunk n'est pas envoyé au LLM
POIDS_LEXICAL = 0.3           # part des mots communs dans le score de re-ranking

# Mots trop courants pour dire de quoi parle une question (écrits sans accents)
MOTS_VIDES = ["les", "des", "une", "est", "que", "qui", "quoi", "quel", "quels", "quelle",
              "quelles", "dans", "pour", "par", "sur", "avec", "sans", "mon", "mes", "son",
              "ses", "ton", "tes", "nous", "vous", "ils", "elles", "leur", "leurs", "cette",
              "ces", "mais", "ont", "aux", "comment", "pourquoi", "quand", "combien", "suis",
              "etre", "avoir", "fait", "faire", "tout", "tous", "plus", "moins", "tres", "ete"]

client = chromadb.PersistentClient(path="./chroma_db")
# distance cosinus : 0 = même sens, plus elle est grande, moins le chunk est proche
collection = client.get_or_create_collection(name="rapport_perso_arthur",configuration={"hnsw": {"space": "cosine"}})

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
        # la fin du texte est déjà dans ce chunk : on s'arrête
        if x+chunk_size>=len(text):
            break

    # un dernier morceau trop court est collé au précédent au lieu d'être perdu
    if len(chunks)>1 and len(chunks[-1])<TAILLE_MIN_CHUNK:
        dernier=chunks.pop()
        chunks[-1]=chunks[-1]+dernier[chunk_overlap:]

    return chunks


def chunk_utile(chunk):
    # trop court : page de garde, bout de phrase
    if len(chunk)<TAILLE_MIN_CHUNK:
        return False
    # pas assez de lettres : sommaire (pointillés), tableau de chiffres
    nb_lettres=0
    for caractere in chunk:
        if caractere.isalpha():
            nb_lettres+=1
    return nb_lettres/len(chunk)>=PROPORTION_MIN_LETTRES


def create_embedding(chunk):
    response = embed(model=MODELE_EMBEDDING,input=chunk)
    return response["embeddings"][0]


def add_chunk(chunk_id, text, embedding, metadata):

    collection.add(
    ids=[chunk_id],
    documents=[text],
    embeddings=[embedding],
    metadatas=[metadata]
    )


def index_pdf(pdf_path, chunk_size=1000, chunk_overlap=100):
    texte= extract_text_from_pdf(pdf_path)
    nb_chunks=0
    for i in range(len(texte)):

        chunk=split_text(texte[i]["text"],chunk_size,chunk_overlap)
        for j in range(len(chunk)):
            # on n'indexe pas la page de garde, le sommaire, etc.
            if chunk_utile(chunk[j]):
                fiche={"chunk_id":pdf_path +"_p" +str(i)+"_c"+str(j),"texte":chunk[j],"embeddings":create_embedding(chunk[j]),"metadata":{"page":texte[i]["pages"],"source":pdf_path}}
                add_chunk(fiche["chunk_id"],fiche["texte"],fiche["embeddings"],fiche["metadata"])
                nb_chunks+=1
    return nb_chunks


def index_documents(chunk_size=1000, chunk_overlap=100):
    nb_chunks=0
    for nom in os.listdir("documents"):
        if nom.endswith(".pdf"):
            nb_chunks+=index_pdf(os.path.join("documents", nom),chunk_size,chunk_overlap)
    return nb_chunks


def retrieve(question,k=3):
    query_embedding=create_embedding(question)
    results = collection.query(query_embeddings=[query_embedding],n_results=min(k,collection.count()),include=["documents","metadatas","distances"])
    return results


def mots_importants(texte):
    # minuscules et sans accents : "Étranger" et "etranger" deviennent le même mot
    texte=unicodedata.normalize("NFKD",texte.lower())
    sans_accents=""
    for caractere in texte:
        if not unicodedata.combining(caractere):
            sans_accents+=caractere

    mots=set()
    for mot in re.findall(r"[a-z0-9]+",sans_accents):
        if len(mot)>2 and mot not in MOTS_VIDES:
            mots.add(mot.rstrip("s"))   # "stages" et "stage" deviennent le même mot
    return mots


def score_lexical(question,texte):
    # part des mots importants de la question qu'on retrouve dans le texte (entre 0 et 1)
    mots_question=mots_importants(question)
    if len(mots_question)==0:
        return 0
    mots_communs=mots_question & mots_importants(texte)
    return len(mots_communs)/len(mots_question)


def rerank(question,results,n=3,distance_max=DISTANCE_MAX,avec_reranking=True):
    candidats=[]
    for i in range(len(results["documents"][0])):
        texte=results["documents"][0][i]
        distance=results["distances"][0][i]
        lexical=score_lexical(question,texte)
        # score = 70 % proximité de sens (1 - distance) + 30 % mots communs
        score=(1-POIDS_LEXICAL)*(1-distance)+POIDS_LEXICAL*lexical
        candidats.append({"texte":texte,"source":results["metadatas"][0][i]["source"],"page":results["metadatas"][0][i]["page"],"distance":distance,"lexical":lexical,"score":score})

    if avec_reranking:
        candidats.sort(key=lambda c: c["score"],reverse=True)

    # on garde les n meilleurs, et jamais un chunk trop éloigné
    nb_envoyes=0
    for c in candidats:
        if c["distance"]<=distance_max and nb_envoyes<n:
            c["envoye"]=True
            nb_envoyes+=1
        else:
            c["envoye"]=False
    return candidats


def build_context(chunks):
    contexte = ""
    for i in range(len(chunks)):
        texte = chunks[i]["texte"]
        source = os.path.basename(chunks[i]["source"])
        page = chunks[i]["page"]
        contexte += f"[Source : {source} — page {page}]\n{texte}\n\n"
    return contexte

def build_rag_prompt(question, context):

    contexte_rag= "CONTEXTE :\n"+ context + "\n\nQUESTION :\n"+question
    return contexte_rag


def ask_rag(question,k=10,n=3,distance_max=DISTANCE_MAX,avec_reranking=True):
    k_plus_proches=retrieve(question,k)
    candidats=rerank(question,k_plus_proches,n,distance_max,avec_reranking)

    chunks_envoyes=[]
    for c in candidats:
        if c["envoye"]:
            chunks_envoyes.append(c)

    # aucun chunk assez proche : on n'appelle pas le LLM, il risquerait d'inventer
    if len(chunks_envoyes)==0:
        return PAS_DE_REPONSE,candidats

    contexte=build_context(chunks_envoyes)
    rag_prompt=build_rag_prompt(question,contexte)
    # le prompt système passe dans un message à part, le contexte et la question dans le message user
    answer=ask_llm([{"role":"system","content":SYSTEM_PROMPT_RAG},{"role":"user","content":rag_prompt}])

    return answer,candidats
