"""Gradio demo for the live presentation (runs the same ONNX models as the API, in-process).

  MODEL_DIR=checkpoints/onnx python -m deploy.demo_gradio          # then open http://127.0.0.1:7860
"""
import os

import gradio as gr
from PIL import Image

from deploy.inference import Detector

MODEL_DIR = os.environ.get("MODEL_DIR", "checkpoints/onnx")


def build(detector: Detector) -> gr.Blocks:
    info = detector.info()

    def run(img: Image.Image, threshold: float, always_localize: bool):
        if img is None:
            return "Upload an image first.", None
        r = detector.analyze(img.convert("RGB"), threshold=threshold, segment="always" if always_localize else "auto",
                              as_image=True)
        label = "AI-generated" if r["prediction"] == "ai_generated" else "Real"
        lines = [f"### {label}",
                 f"P(AI-generated) = **{r['fake_probability']:.3f}** (threshold {threshold:.2f})",
                 f"classifier: {info['classifier']} – {r['latency_ms']['classifier']:.0f} ms"]
        overlay = None
        loc = r["localization"]
        if loc is not None:
            lines.append(f"segmenter: {info['segmenter']} – {r['latency_ms']['segmenter']:.0f} ms; "
                         f"{100 * loc['tampered_fraction']:.1f} % of pixels above 0.5 "
                         f"(max {loc['max_probability']:.2f})")
            overlay = loc["overlay_image"]
        elif detector.segmenter is not None:
            lines.append("Localization not run (image predicted real). Tick the box to run it anyway.")
        return "\n\n".join(lines), overlay

    with gr.Blocks(title="Seeing Is Not Believing") as demo:
        gr.Markdown("# Seeing Is Not Believing\nAI-generated image detection and forgery localization "
                    "(research prototype – see the report for its limitations).")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Image")
                thr = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Decision threshold")
                always = gr.Checkbox(value=False, label="Always run forgery localization")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                txt = gr.Markdown()
                out = gr.Image(type="pil", label="Tampering heatmap (red = likely manipulated)")
        btn.click(run, [inp, thr, always], [txt, out])
    return demo


if __name__ == "__main__":
    build(Detector(MODEL_DIR, int(os.environ.get("ORT_THREADS", 0)))).launch(
        server_name=os.environ.get("GRADIO_HOST", "127.0.0.1"), server_port=int(os.environ.get("GRADIO_PORT", 7860)))
