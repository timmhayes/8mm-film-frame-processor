#!/usr/bin/env python3
"""
Test YOLO model loading and basic inference
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_yolo_model():
    """Test if the YOLO model loads and works correctly"""
    
    # Test model path
    model_path = "sprocket_detection/exp/weights/best.pt"
    
    print(f"Testing YOLO model at: {model_path}")
    print(f"Model exists: {Path(model_path).exists()}")
    
    try:
        # Load model
        print("Loading YOLO model...")
        model = YOLO(model_path)
        print("✓ Model loaded successfully!")
        
        # Load a test image
        input_dir = Path("Input")
        image_files = list(input_dir.glob("*.png"))
        
        if not image_files:
            print("No test images found!")
            return
        
        test_image_path = image_files[0]
        print(f"Testing with image: {test_image_path}")
        
        # Load image
        image = cv2.imread(str(test_image_path))
        if image is None:
            print("Failed to load test image!")
            return
        
        print(f"Image shape: {image.shape}")
        
        # Run inference
        print("Running YOLO inference...")
        results = model(image, conf=0.1, verbose=False)  # Lower confidence for testing
        
        print(f"Results type: {type(results)}")
        print(f"Number of results: {len(results)}")
        
        if len(results) > 0:
            result = results[0]
            print(f"Result type: {type(result)}")
            print(f"Has boxes: {result.boxes is not None}")
            
            if result.boxes is not None:
                boxes = result.boxes
                print(f"Number of detections: {len(boxes)}")
                
                for i, box in enumerate(boxes):
                    conf = box.conf[0].cpu().numpy()
                    cls = box.cls[0].cpu().numpy()
                    xyxy = box.xyxy[0].cpu().numpy()
                    print(f"Detection {i+1}: confidence={conf:.3f}, class={cls}, bbox={xyxy}")
            else:
                print("No detections found")
        
        print("✓ Basic inference test passed!")
        
        # Test saving result
        output_path = "test_yolo_detection.jpg"
        annotated = results[0].plot()
        cv2.imwrite(output_path, annotated)
        print(f"✓ Saved annotated result to: {output_path}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_yolo_model()