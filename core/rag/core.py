from core.embeding import SentenceEmbed, EmbeddingConfig
import pymongo
from typing import Optional
from IPython.display import Markdown
import textwrap
import numpy as np
from config.config import *

class RAG():
    def __init__(self, 
                 llm, 
                 mongoURI: Optional[str] = None,
                 dbName: Optional[str] = None,
                 dbCollection: Optional[str] = None):
        self.embeding_model = SentenceEmbed(EmbeddingConfig(model_name=MODEL_NAME_EMBEDDING))
        self.llm = llm
        self.client = pymongo.MongoClient(mongoURI)
        self.db = self.client[dbName]
        self.collection = self.db[dbCollection]
    
    def get_embeding(self, text):
        if not text.strip():
            return []
        embeding = np.array(self.embeding_model.encode(text)[0])
        return embeding.tolist()
    
    def check_collection(self):
        try:
            collection = self.client.get_collections().collections
            collection_names = [col.names for col in collection]
            return self.collection_name in collection_names
        except Exception as e:
            return False
        
    def vector_search(self,
                      user_query: str,
                      limit = 4):
        
        query_embeding = self.get_embeding(user_query)
                
        if query_embeding is None:
            return "Query or emding false"
        
        vector_search_stage = {
            "$vectorSearch": {
                    "index": "vector_index",
                    "queryVector": query_embeding,
                    "path": "embedding",
                    "numCandidates": 150,
                    "limit": limit,
                }
        }
        
        unset_stage = {
            "$unset": "embedding"
        }
        
        project_stage = {
            "$project": {
                "_id": 1,
                "text": 1,  
                "score": {
                    "$meta": "vectorSearchScore"
                }
            }
        }
        
        pipeline = [vector_search_stage, unset_stage,project_stage]
        
        results = self.collection.aggregate(pipeline=pipeline)
        
        print(results)
        
        return list(results)
    
    def enchane_promt(self, query):
        get_knowledge = self.vector_search(query)
        print(get_knowledge)
        echane_promt = ""
        for result in get_knowledge:
            print(result)
            echane_promt += "\n{}".format(result)
        print(echane_promt)
        return echane_promt
        
    def generate_content(self, prompt):
        return self.llm.generate_content(prompt)

    def _to_markdown(text):
        text = text.replace('•', '  *')
        return Markdown(textwrap.indent(text, '> ', predicate=lambda _: True))
                
         
    