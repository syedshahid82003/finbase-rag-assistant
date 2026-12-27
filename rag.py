"""Load PDFs -> clean -> chunk -> hybrid search -> Gemini answer."""
import os, re
from pathlib import Path
import fitz  # PyMuPDF
import chromadb
from rank_bm25 import BM25Okapi

DATA = Path(__file__).parent / "data"
REFUSAL = "I don't know based on the FinBase documents."
HEADING = re.compile(r"^(section\s+\d+|\d{1,2}(\.\d+)*\.?\s+[A-Z]|Q\d*\s*[:.)])", re.I)

def clean(text):
    text = text.replace("\u25a0", "\u20b9")  # broken rupee symbol
    return re.sub(r"[ \t]+", " ", text).strip()

def chunk_page(text, size=1200):
    """Start a new block at each heading/question, or when a block gets long."""
    blocks, cur = [], ""
    for line in text.split("\n"):
        line = line.strip()
        if cur and (HEADING.match(line) or len(cur) + len(line) > size):
            blocks.append(cur.strip())
            cur = ""
        cur += line + "\n"
    if cur.strip():
        blocks.append(cur.strip())
    return blocks

def key(block):
    # ignore question numbers, case and punctuation so repeats match
    block = re.sub(r"^(Q\s*\d*\s*[:.)]|\d+[.)])", "", block, flags=re.I)
    return re.sub(r"[^a-z0-9\u20b9]", "", block.lower())

def load_chunks(folder=DATA):
    chunks, seen = [], set()
    for pdf in sorted(Path(folder).glob("*.pdf")):
        with fitz.open(pdf) as doc:
            for page_no, page in enumerate(doc, 1):
                for block in chunk_page(clean(page.get_text())):
                    k = key(block)
                    if len(k) < 30 or k in seen:
                        continue
                    seen.add(k)
                    title = pdf.stem.replace("_", " ")
                    chunks.append({"text": block, "source": pdf.name, "page": page_no, "title": title})
    return chunks

def words(text):
    return re.findall(r"[a-z0-9\u20b9]+", text.lower())

class Index:
    def __init__(self):
        self.chunks = load_chunks()
        if not self.chunks:
            raise RuntimeError("No text found. Put the six PDFs inside the data folder.")
        self.bm25 = BM25Okapi([words(c["text"]) for c in self.chunks])
        client = chromadb.EphemeralClient()
        self.col = client.get_or_create_collection("finbase")
        self.col.add(ids=[str(i) for i in range(len(self.chunks))],
                     documents=[c["text"] for c in self.chunks])

    def search(self, query, k=6):
        """Hybrid search: merge keyword and vector rankings (reciprocal rank fusion)."""
        kw = self.bm25.get_scores(words(query))
        kw_rank = sorted(range(len(kw)), key=lambda i: -kw[i])[:20]
        res = self.col.query(query_texts=[query], n_results=min(20, len(self.chunks)))
        vec_rank = [int(i) for i in res["ids"][0]]
        score = {}
        for ranking in (kw_rank, vec_rank):
            for pos, i in enumerate(ranking):
                score[i] = score.get(i, 0) + 1 / (60 + pos)
        return [self.chunks[i] for i in sorted(score, key=score.get, reverse=True)[:k]]

def answer(index, question, history):
    from google import genai
    previous = [m["content"] for m in history if m["role"] == "user"][-1:]
    hits = index.search(" ".join(previous + [question]))
    context = "\n\n".join(f"[{n}] ({h['source']}, page {h['page']})\n{h['text']}"
                          for n, h in enumerate(hits, 1))
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = f"""You are FinBase customer support.
Answer ONLY from the context. If the answer is not there, reply exactly: {REFUSAL}
If the context conflicts or a value is cut off, say so instead of guessing.
Cite the context numbers you used, like [1].

Context:
{context}

Conversation so far:
{chat}

Question: {question}"""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reply = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), contents=prompt).text or REFUSAL
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", reply)}
    sources = [{"n": n, "file": h["source"], "page": h["page"], "text": h["text"][:300]}
               for n, h in enumerate(hits, 1) if n in cited]
    return {"answer": reply, "sources": sources}
