import gradio as gr
import spaces
import torch

@spaces.GPU
def predict(audio):
    if audio is None:
        return "Please upload or record an audio clip."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return f"Received audio on {device} — wire your model inference here."

demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Voice sample"),
    outputs=gr.Textbox(label="Result"),
    title="AI Voice Detection",
)

demo.launch()
