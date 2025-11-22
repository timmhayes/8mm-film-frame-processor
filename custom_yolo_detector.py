"""
Enhanced sprocket detector using custom YOLO model
"""

import os
import cv2
import numpy as np
import json
import logging
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
import torch
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from utils import load_config, get_default_config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CustomYOLOSprocketDetector:
    def __init__(self, model_path="sprocket_detection/exp/weights/best.pt", config_file="config.json", config_dict=None):
        """
        Initialize custom YOLO sprocket detector
        
        Args:
            model_path: Path to trained YOLO model
            config_file: Configuration file path
            config_dict: Optional dictionary to override config file
        """
        # Convert relative paths to absolute paths based on script location
        script_dir = Path(__file__).parent
        
        # Handle model path
        model_path_obj = Path(model_path)
        if not model_path_obj.is_absolute():
            self.model_path = script_dir / model_path_obj
        else:
            self.model_path = model_path_obj
        
        # Handle config file path
        config_path_obj = Path(config_file)
        if not config_path_obj.is_absolute():
            self.config_file = script_dir / config_path_obj
        else:
            self.config_file = config_path_obj
        
        self.model = None
        
        # Load config
        if config_dict:
            self.config = config_dict
        else:
            self.config = load_config(str(self.config_file))
        
        # Detection parameters
        self.confidence_threshold = 0.3
        self.iou_threshold = 0.5
        
        # Statistics
        self.stats = {
            'total_frames': 0,
            'successful_detections': 0,
            'failed_detections': 0,
            'average_confidence': 0.0,
            'processing_times': []
        }
        
        # Initialize the model
        self.setup_model()
    
    def load_config(self):
        """Load configuration from file (Legacy wrapper)"""
        return load_config(str(self.config_file))
    
    def get_default_config(self):
        """Get default configuration (Legacy wrapper)"""
        return get_default_config()
    
    def setup_model(self):
        """Setup the YOLO model"""
        try:
            if not self.model_path.exists():
                logger.warning(f"Custom model not found at {self.model_path}")
                logger.info("Falling back to pre-trained YOLOv8 model")
                
                # Use absolute path for fallback model in script directory
                script_dir = Path(__file__).parent
                fallback_model = script_dir / 'yolov8n.pt'
                self.model = YOLO(str(fallback_model))
                return False
            
            logger.info(f"Loading custom YOLO model from {self.model_path}")
            self.model = YOLO(str(self.model_path))
            
            # Update thresholds from config
            sprocket_config = self.config.get("sprocket_detection", {})
            self.confidence_threshold = sprocket_config.get("confidence_threshold", 0.3)
            self.iou_threshold = sprocket_config.get("iou_threshold", 0.5)
            
            logger.info(f"Model loaded successfully")
            logger.info(f"Confidence threshold: {self.confidence_threshold}")
            logger.info(f"IoU threshold: {self.iou_threshold}")
            
            # Run dummy inference to initialize/fuse model in main thread
            # This prevents race conditions when using ThreadPoolExecutor
            logger.info("Running dummy inference to initialize model...")
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy_img, verbose=False)
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            raise
    
    def detect_sprocket_yolo(self, image):
        """
        Detect sprocket using YOLO model
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            tuple: (x, y, w, h) of detected sprocket or None
        """
        try:
            # Run YOLO inference
            results = self.model(image, conf=self.confidence_threshold, iou=self.iou_threshold, verbose=False)
            
            if len(results) == 0 or results[0].boxes is None:
                return None
            
            boxes = results[0].boxes
            
            # Filter detections in left region of image
            image_height, image_width = image.shape[:2]
            
            # Get config safely
            sprocket_config = self.config.get("sprocket_detection", {})
            left_region_width = int(image_width * sprocket_config.get("left_region_width", 0.3))
            
            best_detection = None
            best_confidence = 0
            
            for box in boxes:
                # Get box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                
                # Convert to xywh format
                x = int(x1)
                y = int(y1)
                w = int(x2 - x1)
                h = int(y2 - y1)
                
                # Check if detection is in left region
                if x < left_region_width:
                    # Validate aspect ratio and size
                    aspect_ratio = w / h if h > 0 else 0
                    area = w * h
                    
                    min_area = sprocket_config.get("min_area", 15)
                    max_area = sprocket_config.get("max_area", 1000)
                    min_aspect = sprocket_config.get("min_aspect_ratio", 0.03)
                    max_aspect = sprocket_config.get("max_aspect_ratio", 0.3)
                    
                    if (min_area <= area <= max_area and 
                        min_aspect <= aspect_ratio <= max_aspect and
                        confidence > best_confidence):
                        best_detection = (x, y, w, h)
                        best_confidence = confidence
            
            if best_detection:
                # Update statistics
                if self.stats['successful_detections'] > 0:
                    self.stats['average_confidence'] = (
                        (self.stats['average_confidence'] * self.stats['successful_detections'] + best_confidence) /
                        (self.stats['successful_detections'] + 1)
                    )
                else:
                    self.stats['average_confidence'] = best_confidence
                return best_detection
            
            return None
            
        except Exception as e:
            logger.error(f"Error in YOLO detection: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def detect_sprocket_opencv_fallback(self, image):
        """
        Fallback OpenCV-based sprocket detection
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            tuple: (x, y, w, h) of detected sprocket or None
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Threshold using OTSU
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours in left region
            image_height, image_width = image.shape[:2]
            left_region_width = int(image_width * self.config["sprocket_detection"]["left_region_width"])
            
            best_sprocket = None
            best_score = 0
            
            for contour in contours:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check if in left region
                if x >= left_region_width:
                    continue
                
                # Calculate properties
                area = cv2.contourArea(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Apply filters
                min_area = self.config["sprocket_detection"]["min_area"]
                max_area = self.config["sprocket_detection"]["max_area"]
                min_aspect = self.config["sprocket_detection"]["min_aspect_ratio"]
                max_aspect = self.config["sprocket_detection"]["max_aspect_ratio"]
                
                if not (min_area <= area <= max_area and min_aspect <= aspect_ratio <= max_aspect):
                    continue
                
                # Position-based scoring (prefer left-most, vertically centered)
                center_y = y + h // 2
                vertical_center = image_height // 2
                vertical_distance = abs(center_y - vertical_center) / image_height
                
                # Score based on area and position
                area_score = min(area / max_area, 1.0)
                position_score = 1.0 - vertical_distance
                total_score = area_score * 0.6 + position_score * 0.4
                
                if total_score > best_score:
                    best_score = total_score
                    best_sprocket = (x, y, w, h)
            
            return best_sprocket
            
        except Exception as e:
            logger.error(f"Error in OpenCV fallback detection: {e}")
            return None
    
    def process_frame(self, image_path, output_dir):
        """
        Process a single frame
        
        Args:
            image_path: Path to input image
            output_dir: Output directory path
            
        Returns:
            bool: True if processing successful
        """
        try:
            import time
            start_time = time.time()
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                logger.error(f"Failed to load image: {image_path}")
                return False
            
            original_height, original_width = image.shape[:2]
            
            # Try YOLO detection first
            sprocket_bbox = self.detect_sprocket_yolo(image)
            detection_method = "YOLO"
            
            # Fallback to OpenCV if YOLO fails
            if sprocket_bbox is None and hasattr(self, 'use_opencv_fallback') and self.use_opencv_fallback:
                sprocket_bbox = self.detect_sprocket_opencv_fallback(image)
                detection_method = "OpenCV"
            
            if sprocket_bbox is None:
                logger.warning(f"No sprocket detected in {image_path}")
                self.stats['failed_detections'] += 1
                return False
            
            x, y, w, h = sprocket_bbox
            
            # Calculate crop region based on sprocket position
            frame_config = self.config.get("frame_processing", {})
            crop_left = frame_config.get("crop_left", 0)
            crop_top = frame_config.get("crop_top", 0)
            
            # Get fixed output dimensions from config
            fixed_width = frame_config.get("fixed_output_width", 1600)
            fixed_height = frame_config.get("fixed_output_height", 1200)
            
            # Horizontal cropping: start from sprocket right edge + offset, extend by fixed width
            crop_left_px = max(0, x + w + crop_left)
            crop_right_px = min(original_width, crop_left_px + fixed_width)
            
            # Vertical cropping: use sprocket center as reference point
            # crop_top offset can be negative (crop above sprocket) or positive (crop below sprocket)
            sprocket_center_y = y + h // 2
            crop_top_px = max(0, sprocket_center_y + crop_top)
            crop_bottom_px = min(original_height, crop_top_px + fixed_height)
            
            # Crop the frame
            if crop_bottom_px <= crop_top_px or crop_right_px <= crop_left_px:
                logger.error(f"Invalid crop region for {image_path}")
                return False
            
            cropped_frame = image[crop_top_px:crop_bottom_px, crop_left_px:crop_right_px]
            
            # Resize to exact fixed dimensions
            final_frame = cv2.resize(cropped_frame, (fixed_width, fixed_height))
            
            # Save processed frame with fixed dimensions
            output_path = output_dir / image_path.name
            cv2.imwrite(str(output_path), final_frame)
            
            logger.debug(f"Output frame size: {fixed_width}x{fixed_height} (fixed)")
            
            # Update statistics
            processing_time = time.time() - start_time
            self.stats['processing_times'].append(processing_time)
            self.stats['successful_detections'] += 1
            
            logger.debug(f"Processed {image_path.name} using {detection_method} in {processing_time:.3f}s")
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            self.stats['failed_detections'] += 1
            return False
    
    def process_all_frames(self, input_dir=None, output_dir=None):
        """
        Process all frames in the input directory
        
        Args:
            input_dir: Input directory path (uses config if None)
            output_dir: Output directory path (uses config if None)
        """
        # Use config paths if not specified
        if input_dir is None:
            input_dir = self.config.get("paths", {}).get("input_directory", "Input")
        if output_dir is None:
            output_dir = self.config.get("paths", {}).get("output_directory", "Output")
            
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # Create output directory
        output_path.mkdir(exist_ok=True)
        
        # Get all image files
        image_files = sorted(list(input_path.glob("*.png")))
        
        if not image_files:
            logger.error(f"No PNG files found in {input_path}")
            return
        
        logger.info(f"Processing {len(image_files)} frames...")
        self.stats['total_frames'] = len(image_files)
        
        # Determine number of workers (leave one core free)
        max_workers = max(1, multiprocessing.cpu_count() - 1)
        logger.info(f"Using {max_workers} workers for parallel processing")
        
        # Process frames with progress bar
        with tqdm(total=len(image_files), desc="Processing frames") as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Create a list of futures
                futures = [
                    executor.submit(self.process_frame, image_file, output_path) 
                    for image_file in image_files
                ]
                
                for future in futures:
                    try:
                        future.result() # Wait for result
                    except Exception as e:
                        logger.error(f"Error in worker thread: {e}")
                    pbar.update(1)
                    
                    # Update progress bar description
                    total_processed = self.stats['successful_detections'] + self.stats['failed_detections']
                    if total_processed > 0:
                        success_rate = (self.stats['successful_detections'] / total_processed) * 100
                        pbar.set_postfix({
                            'Success Rate': f"{success_rate:.1f}%",
                            'Method': 'YOLO' if hasattr(self, 'model') else 'OpenCV'
                        })
        
        # Print final statistics
        self.print_statistics()
    
    def print_statistics(self):
        """Print processing statistics"""
        total_processed = self.stats['successful_detections'] + self.stats['failed_detections']
        success_rate = (self.stats['successful_detections'] / total_processed) * 100 if total_processed > 0 else 0
        
        avg_processing_time = np.mean(self.stats['processing_times']) if self.stats['processing_times'] else 0
        
        print("\n" + "="*50)
        print("PROCESSING STATISTICS")
        print("="*50)
        print(f"Total frames: {self.stats['total_frames']}")
        print(f"Successfully processed: {self.stats['successful_detections']}")
        print(f"Failed to process: {self.stats['failed_detections']}")
        print(f"Success rate: {success_rate:.1f}%")
        print(f"Average confidence: {self.stats['average_confidence']:.3f}")
        print(f"Average processing time: {avg_processing_time:.3f}s per frame")
        print("="*50)
