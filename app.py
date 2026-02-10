import gradio as gr
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load documentation
with open("docs.txt", "r", encoding="utf-8") as f:
    docs = f.read()

# Chunk docs
chunks = [docs[i:i+300] for i in range(0, len(docs), 300)]

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = embedder.encode(chunks)

# Create FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

def show_chunks():
    return "\n\n---\n\n".join(chunks)

with gr.Blocks() as demo:
    gr.Markdown("## 🧠 LLMRestrict ")

    btn = gr.Button("Show document chunks")
    out = gr.Textbox(lines=15, label="Chunks")

    btn.click(show_chunks, outputs=out)

demo.launch()
