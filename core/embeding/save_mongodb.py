# from core.chunking.docling_chunk import DoclingChunk
from base import BaseEmbedding
from langchain_huggingface import HuggingFaceEmbeddings
from pymongo import MongoClient
from config.config import *
from dotenv import load_dotenv
import os

load_dotenv()

Monggodb_Uri = os.getenv('Monggodb_Uri')
DB_NAME = os.getenv('DB_NAME')
DB_COLLECTION = os.getenv('DB_COLLECTION')

client = MongoClient(Monggodb_Uri)

db = client[DB_NAME]
collection = db[DB_COLLECTION]

class MonggoDb(BaseEmbedding):
    def __init__(self, name: str = MODEL_NAME_EMBEDDING):
        self.embeddings = HuggingFaceEmbeddings(model_name=name)
   
    def save_vector_store(self, texts):
        # Duyệt và lưu từng đoạn văn bản với vector
        for text in texts:
            embedding = self.embeddings.embed_documents(text)
            document = {
                "text": text,
                "embedding": embedding
            }
            collection.insert_many(document)
                