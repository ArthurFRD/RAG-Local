import shutil
shutil.rmtree("chroma_db", ignore_errors=True)

from rag import index_documents
index_documents()
print("Base réindexée.")