import gradio as gr

def echo(text):
    return f"You typed: {text}"

with gr.Blocks() as demo:
    gr.Markdown("## ✅ LLMRestrict – Step 2 Running")

    inp = gr.Textbox(label="Input")
    out = gr.Textbox(label="Output")

    btn = gr.Button("Submit")
    btn.click(echo, inp, out)

demo.launch()
