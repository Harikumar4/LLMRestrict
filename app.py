import gradio as gr

# Load documentation
with open("docs.txt", "r", encoding="utf-8") as f:
    docs = f.read()

def show_docs():
    return docs

with gr.Blocks() as demo:
    gr.Markdown("## 📘 LLMRestrict – Step 3 Docs Loaded")

    btn = gr.Button("Show documentation")
    out = gr.Textbox(lines=10, label="Documentation")

    btn.click(show_docs, outputs=out)

demo.launch()
