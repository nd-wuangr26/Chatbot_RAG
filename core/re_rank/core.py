from sentence_transformers import CrossEncoder
import numpy as np

class ReRank():
    def __init__(self, model_name : str = "BAAI/bge-reranker-v2-m3"):
        self.re_rank = CrossEncoder(model_name)
        
    def __call__(self, query : str, passages : list[str]) -> tuple[list[float], list[str]]:
        # Gop query voi chunks 
        query_passages_pairs = ([query, passage] for passage in passages)
        
        # Lay diem cua doan van
        scores = self.re_rank.predict(query_passages_pairs)
        
        # Sort doan van theo diem
        rank_passages = [passage for _, passage in sorted(zip(scores, passages), key=lambda x : x[0], reverse=True)] 
        rank_scores = sorted(scores, reverse=True)
        
        return rank_scores, rank_passages