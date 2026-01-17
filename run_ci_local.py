# run_ci_local.py - Simule le pipeline GitHub Actions localement
import subprocess
import sys
import os

def run_command(cmd, description):
    print(f"\n{'='*60}")
    print(f"📦 {description}")
    print(f"{'='*60}")
    print(f"$ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
        return False
    print(f"✅ Success: {result.stdout}")
    return True

def main():
    print("🚀 Simulating GitHub Actions CI/CD Pipeline")
    print("="*60)
    
    steps = [
        ("pip install ultralytics opencv-python numpy", "Install dependencies"),
        ("python -c \"from ultralytics import YOLO; model = YOLO('models/weights/best.pt'); results = model('samples/street.jpg', verbose=False); print(f'Detections: {len(results[0].boxes)}')\"", "Test YOLO model"),
        ("pip install torchserve torch-model-archiver", "Install TorchServe"),
        ("torch-model-archiver --model-name yolo --version 1.0 --serialized-file models/weights/best.pt --extra-files models/model.py,models/utils.py --handler models/handler.py --export-path ./ --force", "Package TorchServe model"),
        ("ls -lh *.mar", "Check packaged model"),
        ("pip install ultralytics onnx onnxslim", "Install ONNX dependencies"),
        ("python -c \"from ultralytics import YOLO; model = YOLO('models/weights/best.pt'); model.export(format='onnx', imgsz=640, simplify=True)\"", "Export to ONNX"),
        ("ls -lh models/weights/*.onnx", "Check ONNX model"),
    ]
    
    all_passed = True
    for cmd, desc in steps:
        if not run_command(cmd, desc):
            all_passed = False
            break
    
    if all_passed:
        print("\n" + "="*60)
        print("🎉 All CI/CD steps completed successfully!")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("❌ CI/CD simulation failed")
        print("="*60)
        sys.exit(1)

if __name__ == "__main__":
    main()