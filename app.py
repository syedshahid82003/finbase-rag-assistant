import logging
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import rag

load_dotenv()
app = FastAPI(title="FinBase Support Assistant")
index = rag.Index()

class Message(BaseModel):
    role: str
    content: str

class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Message] = []

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.post("/ask")
def ask(body: Ask):
    try:
        return rag.answer(index, body.question, [m.model_dump() for m in body.history])
    except Exception:
        logging.exception("ask failed")
        raise HTTPException(502, "Could not get an answer. Check the API key and try again.")
