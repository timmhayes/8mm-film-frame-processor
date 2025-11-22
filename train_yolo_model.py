#!/usr/bin/env python3
"""
Train a custom YOLO model for sprocket detection
"""

import os
import sys
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO
import logging
import matplotlib.pyplot as plt
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class YOLOTrainer:
    def __init__(self, dataset_path="yolo_dataset", model_name="yolov8n.pt"):
        """
        Initialize YOLO trainer
        
        Args:
            dataset_path: Path to YOLO dataset directory
            model_name: Pre-trained model to use as base (yolov8n.pt, yolov8s.pt, etc.)
        """
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name
        self.model = None
        self.results = None
        
        # Training parameters
        self.training_params = {
            'epochs': 100,
            'batch': 16,
            'imgsz': 640,
            'patience': 20,
            'save': True,
            'cache': False,
            'device': '0',  # Use GPU 0
            'workers': 4,
            'project': 'sprocket_detection',
            'name': 'exp',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'auto',
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            'single_cls': True,  # Single class training
            'rect': False,
            'cos_lr': False,
            'close_mosaic': 10,
            'resume': False,
            'amp': True,  # Automatic Mixed Precision
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'lr0': 0.01,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 1.0,
            'label_smoothing': 0.0,
            'nbs': 64,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0
        }
    
    def check_dataset(self):
        """Check if dataset is properly formatted"""
        logger.info("Checking dataset structure...")
        
        # Check if dataset directory exists
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_path}")
        
        # Check for data.yaml
        yaml_file = self.dataset_path / "data.yaml"
        if not yaml_file.exists():
            raise FileNotFoundError(f"data.yaml not found in {self.dataset_path}")
        
        # Load and validate data.yaml
        with open(yaml_file, 'r') as f:
            data_config = yaml.safe_load(f)
        
        required_keys = ['path', 'train', 'val', 'nc', 'names']
        for key in required_keys:
            if key not in data_config:
                raise ValueError(f"Missing required key '{key}' in data.yaml")
        
        # Check train/val directories
        train_images = self.dataset_path / "images" / "train"
        val_images = self.dataset_path / "images" / "val"
        train_labels = self.dataset_path / "labels" / "train"
        val_labels = self.dataset_path / "labels" / "val"
        
        directories = [train_images, val_images, train_labels, val_labels]
        for directory in directories:
            if not directory.exists():
                raise FileNotFoundError(f"Required directory not found: {directory}")
        
        # Count files
        train_img_count = len(list(train_images.glob("*.png")))
        val_img_count = len(list(val_images.glob("*.png")))
        train_label_count = len(list(train_labels.glob("*.txt")))
        val_label_count = len(list(val_labels.glob("*.txt")))
        
        logger.info(f"Dataset structure validated:")
        logger.info(f"  Train images: {train_img_count}")
        logger.info(f"  Train labels: {train_label_count}")
        logger.info(f"  Val images: {val_img_count}")
        logger.info(f"  Val labels: {val_label_count}")
        
        if train_img_count == 0:
            raise ValueError("No training images found!")
        
        if train_img_count != train_label_count:
            logger.warning(f"Mismatch: {train_img_count} train images but {train_label_count} train labels")
        
        if val_img_count != val_label_count:
            logger.warning(f"Mismatch: {val_img_count} val images but {val_label_count} val labels")
        
        return data_config
    
    def setup_model(self):
        """Setup YOLO model"""
        logger.info(f"Setting up YOLO model: {self.model_name}")
        
        try:
            # Load pre-trained model
            self.model = YOLO(self.model_name)
            logger.info(f"Loaded pre-trained model: {self.model_name}")
            
            # Print model info
            logger.info(f"Model parameters: {sum(p.numel() for p in self.model.model.parameters()):,}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def train(self, **kwargs):
        """Train the YOLO model"""
        if self.model is None:
            raise ValueError("Model not setup. Call setup_model() first.")
        
        # Update training parameters with any provided kwargs
        params = self.training_params.copy()
        params.update(kwargs)
        
        logger.info("Starting YOLO training...")
        logger.info(f"Training parameters: {params}")
        
        try:
            # Start training
            self.results = self.model.train(
                data=str(self.dataset_path / "data.yaml"),
                **params
            )
            
            logger.info("Training completed successfully!")
            return self.results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def validate(self):
        """Validate the trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        logger.info("Validating model...")
        
        try:
            # Run validation
            val_results = self.model.val()
            
            logger.info("Validation completed!")
            logger.info(f"mAP50: {val_results.box.map50:.4f}")
            logger.info(f"mAP50-95: {val_results.box.map:.4f}")
            
            return val_results
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            raise
    
    def export_model(self, format='onnx'):
        """Export trained model to different formats"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Exporting model to {format} format...")
        
        try:
            # Export model
            export_path = self.model.export(format=format)
            logger.info(f"Model exported to: {export_path}")
            return export_path
            
        except Exception as e:
            logger.error(f"Export failed: {e}")
            raise
    
    def test_model(self, test_image_path):
        """Test the trained model on a single image"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Testing model on: {test_image_path}")
        
        try:
            # Run inference
            results = self.model(test_image_path)
            
            # Save results
            output_path = "test_results.jpg"
            results[0].save(output_path)
            
            logger.info(f"Test results saved to: {output_path}")
            
            # Print detections
            for r in results:
                if r.boxes is not None:
                    logger.info(f"Detected {len(r.boxes)} sprockets")
                    for i, box in enumerate(r.boxes):
                        conf = box.conf.item()
                        logger.info(f"  Sprocket {i+1}: confidence {conf:.3f}")
                else:
                    logger.info("No sprockets detected")
            
            return results
            
        except Exception as e:
            logger.error(f"Testing failed: {e}")
            raise
    
    def plot_training_results(self):
        """Plot training results"""
        if self.results is None:
            logger.warning("No training results to plot")
            return
        
        try:
            # The results are usually saved in runs/detect/train/
            results_dir = Path("sprocket_detection/exp")
            if results_dir.exists():
                results_img = results_dir / "results.png"
                if results_img.exists():
                    logger.info(f"Training results plot saved at: {results_img}")
                else:
                    logger.warning("Training results plot not found")
            
        except Exception as e:
            logger.error(f"Failed to access training results: {e}")

def main():
    """Main training function"""
    print("YOLO Sprocket Detection Training")
    print("=" * 40)
    
    # Check if dataset exists
    dataset_path = Path("yolo_dataset")
    if not dataset_path.exists():
        print(f"Error: Dataset directory '{dataset_path}' not found!")
        print("Please run 'create_yolo_dataset.py' first to create and label the dataset.")
        return
    
    try:
        # Initialize trainer
        trainer = YOLOTrainer(dataset_path)
        
        # Check dataset
        data_config = trainer.check_dataset()
        print(f"Dataset validated successfully!")
        print(f"Classes: {data_config['names']}")
        
        # Setup model
        trainer.setup_model()
        
        # Check if GPU is available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on: {device}")
        
        # Train model
        print("\nStarting training...")
        print("This may take a while depending on your hardware and dataset size.")
        
        # Adjust parameters for smaller dataset
        training_params = {
            'epochs': 50,  # Reduce epochs for initial training
            'batch': 8,    # Smaller batch size for smaller datasets
            'imgsz': 416,  # Smaller image size for faster training
            'patience': 10,
            'save_period': 10,
        }
        
        results = trainer.train(**training_params)
        
        # Validate model
        print("\nValidating model...")
        val_results = trainer.validate()
        
        # Test on a sample image
        print("\nTesting model...")
        sample_images = list(Path("yolo_training_data").glob("*.png"))
        if sample_images:
            test_results = trainer.test_model(sample_images[0])
        
        # Export model
        print("\nExporting model...")
        export_path = trainer.export_model('onnx')
        
        # Plot results
        trainer.plot_training_results()
        
        print("\n" + "=" * 40)
        print("Training completed successfully!")
        print(f"Model saved in: sprocket_detection/exp/weights/")
        print(f"Best model: sprocket_detection/exp/weights/best.pt")
        print(f"Exported model: {export_path}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        logger.error(f"Training error: {e}", exc_info=True)

if __name__ == "__main__":
    main()