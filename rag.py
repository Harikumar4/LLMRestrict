import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DOC_FILE = "docs.txt"
CHUNK_SIZE = 400
TOP_K = 4
L2_THRESHOLD = 1.2

with open(DOC_FILE, "r", encoding="utf-8") as f:
    doc_text = f.read()

chunks = [doc_text[i : i + CHUNK_SIZE] for i in range(0, len(doc_text), CHUNK_SIZE)]
if not chunks:
    chunks = [doc_text] if doc_text.strip() else [""]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, convert_to_numpy=True)
embeddings = np.array(embeddings, dtype=np.float32)
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)


def retrieve(question: str) -> str | None:
    q = question.strip()
    q_emb = embedder.encode([q], convert_to_numpy=True)
    q_emb = np.array(q_emb, dtype=np.float32)
    k = min(TOP_K, len(chunks))
    distances, indices = index.search(q_emb, k)
    if float(distances[0][0]) > L2_THRESHOLD:
        return None
    context_chunks = [chunks[i] for i in indices[0]]
    return "\n\n".join(context_chunks)
