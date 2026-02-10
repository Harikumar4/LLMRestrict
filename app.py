import gradio as gr
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REFUSAL = "I don't know based on the documentation."
DOC_FILE = "docs.txt"
DOC_FALLBACK = "docs.txt"
CHUNK_SIZE = 400
L2_THRESHOLD = 1.2
TOP_K = 4
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.1

try:
    with open(DOC_FILE, "r", encoding="utf-8") as f:
        doc_text = f.read()
except FileNotFoundError:
    with open(DOC_FALLBACK, "r", encoding="utf-8") as f:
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

model_name = "microsoft/phi-3-mini-4k-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
rope = getattr(config, "rope_scaling", None)
if rope is not None and (not isinstance(rope, dict) or "type" not in rope):
    factor = rope.get("factor", 1.0) if isinstance(rope, dict) else getattr(rope, "factor", 1.0)
    config.rope_scaling = {"type": "linear", "factor": factor}
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    config=config,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True,
    attn_implementation="eager",
)
model.eval()

SYSTEM_PROMPT = """You answer ONLY from the provided documentation context. Do not use any external knowledge. If the answer is not in the context, you must respond with exactly: "I don't know based on the documentation." Keep answers concise."""


def answer(question: str) -> str:
    if not (question or question.strip()):
        return REFUSAL
    q_emb = embedder.encode([question.strip()], convert_to_numpy=True)
    q_emb = np.array(q_emb, dtype=np.float32)
    distances, indices = index.search(q_emb, min(TOP_K, len(chunks)))
    min_dist = float(distances[0][0])
    if min_dist > L2_THRESHOLD:
        return REFUSAL
    context_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(context_chunks)
    user_content = f"Context:\n{context}\n\nQuestion: {question.strip()}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return reply.strip() or REFUSAL


with gr.Blocks() as demo:
    gr.Markdown("## Documentation-only Q&A")
    question = gr.Textbox(label="Question", lines=2, placeholder="Ask about the documentation...")
    btn = gr.Button("Submit")
    answer_out = gr.Textbox(label="Answer", lines=10, interactive=False)
    btn.click(answer, inputs=[question], outputs=[answer_out])

demo.launch()
