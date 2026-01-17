# export_onnx.py
from ultralytics import YOLO
import torch

print("Exporting YOLO model to ONNX...")

# Charger le modèle
model = YOLO('models/weights/best.pt')

# Exporter en ONNX
success = model.export(
    format='onnx',
    imgsz=640,
    opset=12,
    simplify=True,
    dynamic=False,
    half=False
)

if success:
    print("✅ ONNX export successful!")
    print("File saved as:", 'models/weights/best.onnx')
else:
    print("❌ ONNX export failed")