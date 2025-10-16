from fastapi import FastAPI, Depends,HTTPException
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sentence_transformers import SentenceTransformer,util 
from fastapi import Request
from sqlalchemy.orm import Session
from typing import List
import torch
from elasticsearch import Elasticsearch
from redis import Redis
import json

app = FastAPI()

DATABASE_URL = "postgresql://myuser:1604@localhost:5432/documents_db"
Base = declarative_base()
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    content = Column(Text)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
model = SentenceTransformer('all-MiniLM-L6-v2')

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, index=True)
    api_calls = Column(Integer, default=1)

Base.metadata.create_all(bind=engine)

MAX_API_CALLS = 5

redis_cache = Redis(host="localhost", port=6379, db=0)


@app.post("/search")
async def search(request: Request, session: Session = Depends(get_db)):
    query = await request.json()
    user_id = query.get("user_id")
    query_text = query.get("text")
    top_k = query.get("top_k", 5)
    cache_key = f"search:{query_text}:{top_k}"

    cached_result = redis_cache.get(cache_key)
    if cached_result:
        return json.loads(cached_result)
    
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text is required")

    user = session.query(User).filter(User.user_id == user_id).first()
    if user:
        if user.api_calls >= MAX_API_CALLS:
            raise HTTPException(status_code=429, detail="API rate limit exceeded")
        user.api_calls += 1
    else:
        user = User(user_id=user_id, api_calls=1)
        session.add(user)

    session.commit()

    query_embedding = model.encode(query_text, convert_to_tensor=True)

    
    documents = session.query(Document).all()

    
    document_embeddings = [model.encode(doc.content, convert_to_tensor=True) for doc in documents]

    
    similarities = torch.nn.functional.cosine_similarity(query_embedding, torch.stack(document_embeddings))

    
    sorted_docs = sorted(
        zip(documents, similarities),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    return {
        "results": [{
            "title": doc.title,
            "content": doc.content,
            "score": similarity.item()
        } for doc, similarity in sorted_docs]
    }
    redis_cache.set(cache_key, json.dumps(result))

    return result 


@app.get("/health")
async def health():
    return {"status": "API is active"}






