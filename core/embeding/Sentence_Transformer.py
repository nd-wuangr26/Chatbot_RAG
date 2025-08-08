from langchain_huggingface import HuggingFaceEmbeddings
from .base import BaseEmbedding, EmbeddingConfig
from config.config import * 


class SentenceEmbed(BaseEmbedding):
    def __init__(self, config: EmbeddingConfig):
        super().__init__(config.model_name)
        self.config = config
        self.embeddings = HuggingFaceEmbeddings(model_name = config.model_name)

    def encode(self, text):
        return self.embeddings.embed_documents(text)
