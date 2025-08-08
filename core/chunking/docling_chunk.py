from pymongo import MongoClient
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from config.config import *
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

Monggodb_Uri = os.getenv('Monggodb_Uri')
DB_NAME = os.getenv('DB_NAME')
DB_COLLECTION = os.getenv('DB_COLLECTION')

class DoclingChunk():
    def __init__(self, model_name: str = MODEL_NAME_EMBEDDING, file_path: str = DOCUMENT_PATH):
        self.embed_model_id = model_name
        self.file_path = file_path
        self.embeddings = HuggingFaceEmbeddings(model_name = model_name)
        
        self.client = MongoClient(Monggodb_Uri)

        self.db = self.client[DB_NAME]
        self.collection = self.db[DB_COLLECTION]
        
    def load_docling(self):
        """Load documents from Docling."""
        EXPORT_TYPE = ExportType.DOC_CHUNKS
        loader = DoclingLoader(file_path=self.file_path,
                               export_type=EXPORT_TYPE,
                               chunker=HybridChunker(tokenizer=self.embed_model_id))
        documents = loader.load()
        return documents
       
    def save_vector_store(self, texts):
        """Embed và lưu từng chunk vào MongoDB."""
        docs_to_insert = []
        for text in texts:
            embedding = self.embeddings.embed_documents([text.page_content])[0]  # Lấy phần tử đầu
            doc = {
                "text": text.page_content,
                "embedding": embedding
            }
            docs_to_insert.append(doc)

        # Lưu tất cả một lượt
        self.collection.insert_many(docs_to_insert)
        print(f"Đã lưu {len(docs_to_insert)} chunks vào MongoDB.")
    
if __name__ == "__main__":
    chunker = DoclingChunk()
    docs = chunker.load_docling()
    print(f"Mẫu chunk: {docs[:1]}")
    chunker.save_vector_store(docs)
