
"""
BATCH JOB (Run this only once)

PDF -> Text Chunks -> Embeddings -> FAISS Database
-> Save the FAISS database in the faiss_index folder
"""

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Step 1: Load the PDF document
file_path = os.path.join("documents", "tcs.pdf")

loader = PyPDFLoader(file_path)
documents = loader.load()

print("Total number of documents:", len(documents))


# Step 2: Split the documents into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

mychunks = splitter.split_documents(documents)

print("Total number of chunks:", len(mychunks))


# Step 3: Initialize the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)


# Step 4: Create the FAISS vector database
vector_store = FAISS.from_documents(
    documents=mychunks,
    embedding=embeddings
)


# Step 5: Save the FAISS database locally
vector_store.save_local("faiss_index")

print("PDF successfully processed and saved into the FAISS database!")
