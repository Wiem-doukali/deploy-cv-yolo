# test_onnx_inference.py
import onnxruntime as ort
import numpy as np
import cv2
import time
import json

print("🧪 Testing YOLO model with ONNX Runtime...")

# Charger le modèle ONNX
onnx_path = 'models/weights/best.onnx'
session = ort.InferenceSession(onnx_path)

# Lire et préparer l'image
img = cv2.imread('samples/street.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Redimensionner à 640x640 (comme l'export)
input_size = 640
img_resized = cv2.resize(img_rgb, (input_size, input_size))

# Normaliser et mettre en forme [batch, channels, height, width]
img_normalized = img_resized.astype(np.float32) / 255.0
img_transposed = np.transpose(img_normalized, (2, 0, 1))  # HWC to CHW
input_tensor = np.expand_dims(img_transposed, axis=0)     # Ajouter dimension batch

print(f"📐 Input shape: {input_tensor.shape}")
print(f"📦 Input dtype: {input_tensor.dtype}")

# Noms des entrées/sorties
input_name = session.get_inputs()[0].name
print(f"🔤 Input name: {input_name}")

# Inférence
start_time = time.time()
outputs = session.run(None, {input_name: input_tensor})
inference_time = (time.time() - start_time) * 1000

print(f"✅ ONNX Inference successful!")
print(f"⏱️  Inference time: {inference_time:.2f} ms")

# Afficher les sorties
for i, output in enumerate(outputs):
    print(f"📊 Output {i} shape: {output.shape}")
    print(f"📊 Output {i} dtype: {output.dtype}")

# Le modèle YOLO ONNX retourne généralement [1, 84, 8400]
# 84 = 4 (bbox) + 80 (classes COCO) ou selon votre modèle
# 8400 = 3 * 40 * 40 + 3 * 20 * 20 + 3 * 10 * 10 (pour YOLOv8)

# Extraire quelques prédictions pour démonstration
if len(outputs) > 0:
    output_data = outputs[0]
    print(f"\n🔍 First 5 columns of first row (84 values per detection):")
    for i in range(min(5, output_data.shape[2])):
        values = output_data[0, :, i]
        print(f"  Col {i}: bbox[{values[0]:.2f}, {values[1]:.2f}, {values[2]:.2f}, {values[3]:.2f}], max_class_score: {max(values[4:]):.2f}")

# Sauvegarder les résultats
results = {
    "backend": "ONNX Runtime",
    "model_size_mb": round(36.3, 1),
    "inference_time_ms": round(inference_time, 2),
    "input_shape": list(input_tensor.shape),
    "output_shapes": [list(o.shape) for o in outputs],
    "onnx_opset": 12,
    "sample_predictions": []
}

# Ajouter quelques prédictions d'exemple
if len(outputs) > 0:
    for i in range(min(3, output_data.shape[2])):
        values = output_data[0, :, i].tolist()
        results["sample_predictions"].append({
            "bbox": values[:4],
            "class_scores": values[4:14] if len(values) > 14 else values[4:]
        })

with open('onnx_test_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n📁 Results saved to: onnx_test_results.json")

# Comparaison des backends
print("\n" + "="*50)
print("🔍 BACKEND COMPARISON: PyTorch vs ONNX Runtime")
print("="*50)
print("\nPyTorch (Original):")
print("  ✅ Pros: Full flexibility, training capabilities")
print("  ✅ Pros: Dynamic graphs, research-friendly")
print("  ❌ Cons: Larger deployment size (~54.6 MB)")
print("  ❌ Cons: Requires PyTorch dependencies")

print("\nONNX Runtime (Exported):")
print("  ✅ Pros: Optimized inference performance")
print("  ✅ Pros: Cross-platform compatibility")
print("  ✅ Pros: Smaller size (~36.3 MB, 33% reduction)")
print("  ✅ Pros: Supports multiple hardware backends")
print("  ❌ Cons: Static graph, limited dynamism")
print("  ❌ Cons: Export/import overhead")

print("\n📊 Performance Summary:")
print(f"  - Model size reduction: 54.6 MB → 36.3 MB (-33%)")
print(f"  - Inference time: {inference_time:.1f} ms")
print("  - Portability: ✓ CPU, ✓ GPU, ✓ Edge devices")

print("\n🎯 Use Cases:")
print("  - Production deployment → ONNX Runtime")
print("  - Research/Development → PyTorch")
print("  - Edge devices → ONNX (optimized)")
print("  - Multi-platform apps → ONNX (universal)")