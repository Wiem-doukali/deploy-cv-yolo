# models/utils.py
# Utility functions for YOLO model

from tkinter import Image


def load_image(image_bytes):
    """
    Load image from bytes
    """
    from PIL import Image
    import io
    
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return image

def resize_image(image, target_size=(640, 640)):
    """
    Resize image to target size
    """
    return image.resize(target_size, Image.Resampling.LANCZOS)