"""
Frame processing script using CustomYOLOSprocketDetector
"""

from pathlib import Path
from custom_yolo_detector import CustomYOLOSprocketDetector
import logging
from utils import setup_logging

# Set up logging
logger = setup_logging(__name__)

def main():
    """Main function"""
    print("Custom YOLO Sprocket Detection")
    print("=" * 40)
    
    try:
        # Initialize detector
        detector = CustomYOLOSprocketDetector()
        
        # Check if model was loaded successfully
        if detector.model is None:
            print("Warning: Custom YOLO model not found. Using fallback detection.")
            detector.use_opencv_fallback = True
        
        # Check input directory from config
        input_dir = Path(detector.config.get("paths", {}).get("input_directory", "Input"))
        if not input_dir.exists():
            print(f"Error: Input directory '{input_dir}' not found!")
            print(f"Please check the 'paths.input_directory' setting in your config.json file.")
            return
        
        # Count input files
        image_files = list(input_dir.glob("*.png"))
        if not image_files:
            print(f"Error: No PNG files found in '{input_dir}'!")
            return
        
        print(f"Found {len(image_files)} frames to process")
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {detector.config.get('paths', {}).get('output_directory', 'Output')}")
        
        # Process all frames
        detector.process_all_frames()
        
        print("\nProcessing completed!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}", exc_info=True)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()