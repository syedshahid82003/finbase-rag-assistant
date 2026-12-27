"""Run once on your laptop: reads the PDFs and saves chunks + embeddings to index.json."""
import json
from dotenv import load_dotenv
import rag

load_dotenv()
chunks = rag.load_chunks()
if not chunks:
    raise SystemExit("No PDFs found in the data folder.")
vectors = []
for n, chunk in enumerate(chunks, 1):
    vectors.append([round(float(x), 5) for x in rag.embed(chunk["text"])])
    if n % 10 == 0 or n == len(chunks):
        print(f"{n}/{len(chunks)}", flush=True)
rag.INDEX_FILE.write_text(json.dumps({"chunks": chunks, "vectors": vectors}), encoding="utf-8")
print("Saved index.json")
