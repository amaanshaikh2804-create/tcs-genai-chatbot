"""
BATCH JOB (sirf ek baar chalana hai)
PDF -> chunks -> embeddings -> FAISS DB -> faiss_index folder me save
"""
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Step 1: PDF load
file_path = os.path.join("documents", "tcs.pdf")
loader = PyPDFLoader(file_path)
documents = loader.load()
print("Total documents:", len(documents))

# Step 2: Chunks banao
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
mychunks = splitter.split_documents(documents)
print("Total chunks:", len(mychunks))

# Step 3: Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Step 4: FAISS DB banao
vector_store = FAISS.from_documents(documents=mychunks, embedding=embeddings)

# Step 5: Local folder me save karo
vector_store.save_local("faiss_index")
print("Successfully saved PDF into FAISS DB...")
