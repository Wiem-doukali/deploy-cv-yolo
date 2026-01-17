# models/handler.py 
import torch
import io
import json
import base64
import os
import logging
from PIL import Image
import numpy as np
import traceback

# Set up logging
logger = logging.getLogger(__name__)

class YOLOHandler:
    def __init__(self):
        self.model = None
        self.device = None
        self.initialized = False
        self.context = None

    def initialize(self, context):
        """
        Initialize model - CORRIGÉ
        """
        try:
            self.context = context
            
            # CORRECTION : Utiliser system_properties au lieu de manifest
            model_dir = context.system_properties.get("model_dir")
            logger.info(f"Model directory: {model_dir}")
            
            # Chercher le fichier .pt dans le dossier du modèle
            if model_dir:
                # Lister tous les fichiers .pt dans model_dir
                model_files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
                logger.info(f"Model files found: {model_files}")
                
                if model_files:
                    # Prendre le premier fichier .pt trouvé
                    model_pt_path = os.path.join(model_dir, model_files[0])
                    logger.info(f"Loading model from: {model_pt_path}")
                else:
                    # Si pas de .pt, essayer de trouver le modèle par défaut
                    model_pt_path = os.path.join(model_dir, "model.pt")
                    logger.info(f"Trying default model path: {model_pt_path}")
            else:
                # Fallback : si pas de model_dir, utiliser le chemin par défaut
                model_pt_path = "models/weights/best.pt"
                logger.info(f"Using fallback model path: {model_pt_path}")
            
            # Import and create model
            from model import YOLOModel
            self.model = YOLOModel(model_pt_path)
            
            # Set device
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info(f"Using device: {self.device}")
            
            # Move model to device
            self.model.to(self.device)
            
            self.initialized = True
            logger.info("Model initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}")
            logger.error(traceback.format_exc())
            raise

    def preprocess(self, data):
        """
        Preprocess input data - extract image
        """
        try:
            # Get the first request
            request = data[0]
            
            # Get image data
            image_data = request.get("body") or request.get("data")
            
            if image_data is None:
                raise ValueError("No image data found in request")
            
            # If it's bytes, use directly
            if isinstance(image_data, bytes):
                image_bytes = image_data
            # If it's base64 string
            elif isinstance(image_data, str):
                image_bytes = base64.b64decode(image_data)
            else:
                raise ValueError(f"Unsupported image data type: {type(image_data)}")
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Convert to numpy array
            image_np = np.array(image)
            
            return image_np
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            raise

    def inference(self, image_np):
        """
        Run inference
        """
        try:
            detections = self.model.predict(image_np)
            return detections
        except Exception as e:
            logger.error(f"Error in inference: {str(e)}")
            raise

    def postprocess(self, inference_output):
        """
        Format inference results
        """
        try:
            # Convert to JSON-serializable format
            result = {
                "detections": inference_output,
                "count": len(inference_output)
            }
            return [result]
        except Exception as e:
            logger.error(f"Error in postprocessing: {str(e)}")
            raise

    def handle(self, data, context):
        """
        Main handler function
        """
        try:
            if not self.initialized:
                self.initialize(context)
            
            # Preprocess
            processed_data = self.preprocess(data)
            
            # Inference
            inference_result = self.inference(processed_data)
            
            # Postprocess
            final_result = self.postprocess(inference_result)
            
            return final_result
            
        except Exception as e:
            logger.error(f"Error in handle: {str(e)}\n{traceback.format_exc()}")
            return [{"error": str(e)}]

# Create handler instance
_handler = YOLOHandler()

def handle(data, context):
    """
    TorchServe entry point
    """
    return _handler.handle(data, context)