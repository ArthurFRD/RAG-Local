import shutil
shutil.rmtree("chroma_db", ignore_errors=True)

from rag import index_documents
nb_chunks=index_documents()
print(f"Base réindexée : {nb_chunks} chunks.")
