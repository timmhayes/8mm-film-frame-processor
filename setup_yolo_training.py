#!/usr/bin/env python3
"""
Quick setup script for YOLO sprocket detection training
"""

import os
import sys
from pathlib import Path
import random
import shutil

def create_sample_dataset():
    """Create a sample dataset for quick testing"""
    input_dir = Path("yolo_training_data")
    output_dir = Path("yolo_dataset")
    
    # Create directories
    output_dir.mkdir(exist_ok=True)
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    # Get sample images
    image_files = list(input_dir.glob("*.png"))
    if not image_files:
        print("No PNG files found in Input directory!")
        return False
    
    # Take a small sample for quick setup
    sample_size = min(50, len(image_files))
    sample_files = random.sample(image_files, sample_size)
    
    # Split 80/20
    split_idx = int(0.8 * len(sample_files))
    train_files = sample_files[:split_idx]
    val_files = sample_files[split_idx:]
    
    print(f"Creating sample dataset with {len(train_files)} train and {len(val_files)} val images")
    
    # Copy files (without labels for now - user will label them)
    for split_name, files in [("train", train_files), ("val", val_files)]:
        for image_file in files:
            dst_image = output_dir / "images" / split_name / image_file.name
            shutil.copy2(image_file, dst_image)
    
    # Create data.yaml
    yaml_content = f"""# YOLO dataset configuration
path: {output_dir.absolute()}  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')

# Classes
nc: 1  # number of classes
names: ['sprocket']  # class names
"""
    
    with open(output_dir / "data.yaml", 'w') as f:
        f.write(yaml_content)
    
    print(f"Sample dataset created in {output_dir}")
    return True

def print_workflow():
    """Print the complete workflow"""
    print("""
YOLO Sprocket Detection Training Workflow
=========================================

1. LABEL DATA (Required first step):
   python create_yolo_dataset.py
   
   This opens a GUI tool where you can:
   - Draw bounding boxes around sprockets
   - Navigate through images
   - Save annotations automatically
   - Generate the final YOLO dataset

2. TRAIN MODEL:
   python train_yolo_model.py
   
   This will:
   - Validate your dataset
   - Train a custom YOLO model
   - Save the best model weights
   - Export the model for deployment

3. USE TRAINED MODEL:
   python process_frames.py
   
   This will:
   - Load your trained model
   - Process all frames with improved accuracy
   - Fall back to OpenCV if model not found

TIPS:
- Start by labeling at least 50-100 images for good results
- Focus on clear sprocket examples with good visibility
- Include variety: different lighting, positions, etc.
- The more data you label, the better the model will perform

Current Status:
""")
    
    # Check current status
    input_dir = Path("yolo_training_data")
    dataset_dir = Path("yolo_dataset")
    model_path = Path("sprocket_detection/exp/weights/best.pt")
    
    print(f"✓ Input frames: {len(list(input_dir.glob('*.png')))} images" if input_dir.exists() else "✗ No input directory")
    
    if dataset_dir.exists():
        train_images = len(list((dataset_dir / "images" / "train").glob("*.png"))) if (dataset_dir / "images" / "train").exists() else 0
        train_labels = len(list((dataset_dir / "labels" / "train").glob("*.txt"))) if (dataset_dir / "labels" / "train").exists() else 0
        print(f"✓ Dataset: {train_images} images, {train_labels} labeled" if train_images > 0 else "○ Dataset directory exists but no data")
    else:
        print("○ No dataset directory (will be created during labeling)")
    
    print(f"✓ Trained model available" if model_path.exists() else "○ No trained model (train after labeling)")
    
    print("\nReady to start labeling? Run: python create_yolo_dataset.py")

def main():
    print("YOLO Sprocket Detection Setup")
    print("=" * 40)
    
    # Check if we have input images
    input_dir = Path("yolo_training_data")
    if not input_dir.exists():
        print("Error: Input directory not found!")
        print("Please make sure you have frames in the yolo_training_data directory.")
        return
    
    image_files = list(input_dir.glob("*.png"))
    if not image_files:
        print("Error: No PNG files found in Input directory!")
        return
    
    print(f"Found {len(image_files)} frames for training")
    
    # Print workflow
    print_workflow()

if __name__ == "__main__":
    main()