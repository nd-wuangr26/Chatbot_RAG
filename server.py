from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from core.embeding import SentenceEmbed, EmbeddingConfig
from core.rag.core import RAG
from core.router import SematicRouter, Route, productSample, chitchatSample
from core.llm import GeminiLLM
from core.reflection import Reflection
from core.re_rank import ReRank
from config.config import *
from typing import List, Dict, Any
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import time


load_dotenv()

LLM_KEY = os.getenv('Gemini_api_key')
MONGGODB_URI = os.getenv('Monggodb_Uri')
DB_NAME = os.getenv('DB_NAME')
DB_COLLECTION = os.getenv('DB_COLLECTION')

# --- Semantic Router Setup --- #

PRODUCT_ROUTE_NAME = 'products' # define products route name
CHITCHAT_ROUTE_NAME = 'chitchat'

Embeding = SentenceEmbed(EmbeddingConfig(model_name=MODEL_NAME_EMBEDDING))
productRoute = Route(name=PRODUCT_ROUTE_NAME, samples=productSample)
chitchatRoute = Route(name=CHITCHAT_ROUTE_NAME, samples=chitchatSample)
semanticRouter = SematicRouter(Embeding, routes=[productRoute, chitchatRoute])

# --- End Semantic Router Setup --- #

# --- Set up LLMs --- #

LLM = GeminiLLM(api_key=LLM_KEY)

# --- End Set up LLMs --- #

# --- Relection Setup --- #

reflection = Reflection(llm=LLM)

# --- End Reflection Setup --- #

# Initialize RAG
rag = RAG(
    mongoURI=MONGGODB_URI,
    dbName=DB_NAME,
    dbCollection=DB_COLLECTION,
    llm=LLM,
)
reranker = ReRank(model_name="BAAI/bge-reranker-v2-m3")
def process_query(query):
    return query.lower()

# Initialize FastAPI app
app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Có thể thay đổi thành domain cụ thể cho production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request model
class MessagePart(BaseModel):
    text: str

class Message(BaseModel):
    role: str = None
    parts: List[MessagePart]

class QueryRequest(BaseModel):
    messages: List[Dict[str, Any]]

@app.post("/api/search")
async def handle_query(request: List[Dict[str,Any]]):
    try:
        data = list(request)
        query = data[-1]["parts"][0]['text']
        query = process_query(query)
                
        if not query:
            raise HTTPException(status_code=400, detail='No query provided')
        start = time.time()
        GuideRoute = semanticRouter.guide(query)[1]
        end = time.time()
        print('Time process semanticRouter: {} seconds'.format(end - start))
                
        if GuideRoute == PRODUCT_ROUTE_NAME:
            print('Use RAG')
            reflection_query = reflection(data)
            query = reflection_query
            print(query)
            
            start
            source_information = rag.enchane_promt(query).replace("<br>", "\n")
            end
            print('Time process GuideRoute: {} seconds'.format(end - start))
            
            combined_information = f"bạn là trợ lý tuyển sinh cho trường đại học với đa dạng ngành học. Câu hỏi của người dùng là:{query}\nTrả lời câu hỏi dựa vào các thông tin dưới đây: {source_information}."
            
            data.append({
                "role": "user",
                "parts": [
                    {
                        "text": combined_information,
                    }
                ]
            })
            response = rag.generate_content(data)
            
        else:
            print('Use LLM ori')
            response = LLM.generate_content(query)
        
        print("DEBUG RESPONSE:", type(response), response)

            
        return {
            'parts':
                [
                    {
                        'text':response,
                    }
                ],
                'role':'model'
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)