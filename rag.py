"""Load PDFs -> clean -> chunk -> hybrid search -> Gemini answer."""
import json, os, re, time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

DATA = Path(__file__).parent / "data"
INDEX_FILE = Path(__file__).parent / "index.json"
EMBED_MODEL = "models/gemini-embedding-001"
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
    import fitz  # PyMuPDF, only needed to build the index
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

def embed(text):
    """One embedding from Gemini. Waits and retries if the free rate limit is hit."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for attempt in range(6):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL, contents=text,
                config=types.EmbedContentConfig(output_dimensionality=768))
            v = np.array(result.embeddings[0].values)
            return v / np.linalg.norm(v)
        except Exception as error:
            if "429" not in str(error) or attempt == 5:
                raise
            time.sleep(30)

class Index:
    def __init__(self):
        if not INDEX_FILE.exists():
            raise RuntimeError("index.json is missing. Run: python build_index.py")
        saved = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        self.chunks = saved["chunks"]
        self.vectors = np.array(saved["vectors"])
        self.bm25 = BM25Okapi([words(c["text"]) for c in self.chunks])

    def search(self, query, k=6):
        """Hybrid search: merge keyword and vector rankings (reciprocal rank fusion)."""
        kw = self.bm25.get_scores(words(query))
        kw_rank = sorted(range(len(kw)), key=lambda i: -kw[i])[:20]
        vec_rank = [int(i) for i in np.argsort(-(self.vectors @ embed(query)))[:20]]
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
