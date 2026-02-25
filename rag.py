from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from typing import Any, List, Dict
import uuid
import os 

class EmbeddingManager:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            print("Loading model:", self.model_name)
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("Embedding model is not loaded.")
        return self.model.encode(texts, show_progress_bar=False)

class VectorStore:
    def __init__(self, collection_name: str = "my_rag_collection",
                 persist_directory: str = "data/vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self.initialize_store()

    def initialize_store(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF embeddings for RAG"}
            )
            print(f"Vector store '{self.collection_name}' initialized.")
        except Exception as e:
            print("Error initializing vector store:", e)
            raise

    def add_documents(self, documents, embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        ids = [f"doc_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(documents))]
        metadatas = [dict(doc.metadata) for doc in documents]
        texts = [doc.page_content for doc in documents]
        embeddings_list = embeddings.tolist()

        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=texts
        )

class RAGPipeline:
    def __init__(self, pdf_path: str = "Data"):
        self.pdf_path = pdf_path
        self.embedding_manager = EmbeddingManager()
        self.vector_store = VectorStore(persist_directory="vector_store_db")
        
        # If collection is empty, load and ingest
        if self.vector_store.collection.count() == 0:
            self.ingest_data()

    def ingest_data(self):
        print(f"Ingesting data from {self.pdf_path}...")
        documents = []
        if os.path.exists(self.pdf_path):
            for file in os.listdir(self.pdf_path):
                if file.endswith(".pdf"):
                    loader = PyMuPDFLoader(os.path.join(self.pdf_path, file))
                    documents.extend(loader.load())
        
        if not documents:
            print("No documents found to ingest.")
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        texts = [c.page_content for c in chunks]
        embeddings = self.embedding_manager.generate_embeddings(texts)
        self.vector_store.add_documents(chunks, embeddings)
        print(f"Ingested {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                retrieved_docs.append({
                    
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1 - results["distances"][0][i]
                })
        return retrieved_docs

def get_rag_pipeline():
    """Helper to initialize and return the pipeline."""
    return RAGPipeline()