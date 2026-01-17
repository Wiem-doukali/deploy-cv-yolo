# models/model.py 
import torch
import torch.nn as nn
from ultralytics import YOLO
import numpy as np

class YOLOModel:
    def __init__(self, model_path):
        """
        Initialize YOLO model from weights file
        """
        print(f"Initializing YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def predict(self, image_np):
        """
        Run inference on an image
        """
        # Run inference
        results = self.model(image_np)
        
        # Process results
        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    detection = {
                        'bbox': box.xyxy[0].tolist(),  # [x1, y1, x2, y2]
                        'confidence': float(box.conf[0]),
                        'class': int(box.cls[0]),
                        'class_name': result.names[int(box.cls[0])]
                    }
                    detections.append(detection)
        
        return detections
    
    def to(self, device):
        """
        Move model to device (for compatibility)
        """
        self.device = device
        return self
    
    def eval(self):
        """
        Set model to evaluation mode
        """
        return self