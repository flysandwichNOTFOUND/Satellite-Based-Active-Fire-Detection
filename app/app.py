"""Prototype UI: upload a satellite image -> bounding boxes + confidence (Feb 2-6)."""
import gradio as gr
from ultralytics import YOLO

model = YOLO("weights/best.pt")


def detect(image):
    result = model.predict(image, conf=0.25, verbose=False)[0]
    rows = [[f"{b.conf.item():.2f}", *[round(v) for v in b.xyxy[0].tolist()]] for b in result.boxes]
    return result.plot()[:, :, ::-1], rows


demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy", label="Satellite image"),
    outputs=[gr.Image(label="Detections"),
             gr.Dataframe(headers=["confidence", "x1", "y1", "x2", "y2"])],
    title="Active-Fire Detection (research prototype, not for operational use)",
)

if __name__ == "__main__":
    demo.launch()
