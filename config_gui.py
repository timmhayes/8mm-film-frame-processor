#!/usr/bin/env python3
"""
Interactive GUI for configuring 8mm film processing parameters with real-time preview.
Allows users to adjust cropping settings and see the effects on sample frames.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import json
from pathlib import Path
import os
import logging
from utils import load_config, get_default_config, setup_logging

# Set up logging
logger = setup_logging(__name__)

class ConfigGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("8mm Film Processing Configuration")
        self.root.geometry("1400x900")
        
        # Configuration data
        self.config = load_config()
        self.sample_frames = []
        self.current_frame_index = 0
        self.original_frame = None
        self.processed_frame = None
        
        # Use CustomYOLOSprocketDetector for sprocket detection
        self.detector = None
        self.setup_detector()
        
        # UI Variables
        self.crop_left_var = tk.IntVar(value=self.config["frame_processing"]["crop_left"])
        self.crop_top_var = tk.IntVar(value=self.config["frame_processing"]["crop_top"])
        self.frame_index_var = tk.IntVar(value=0)
        
        # Fixed output dimensions (will be initialized in setup_controls)
        self.fixed_width_var = None
        self.fixed_height_var = None
        
        # Sprocket detection variables
        self.min_area_var = tk.IntVar(value=self.config["sprocket_detection"]["min_area"])
        self.max_area_var = tk.IntVar(value=self.config["sprocket_detection"]["max_area"])
        self.min_aspect_var = tk.DoubleVar(value=self.config["sprocket_detection"]["min_aspect_ratio"])
        self.max_aspect_var = tk.DoubleVar(value=self.config["sprocket_detection"]["max_aspect_ratio"])
        self.left_region_var = tk.DoubleVar(value=self.config["sprocket_detection"]["left_region_width"])
        self.confidence_var = tk.DoubleVar(value=self.config["sprocket_detection"]["confidence_threshold"])
        self.iou_var = tk.DoubleVar(value=self.config["sprocket_detection"]["iou_threshold"])
        
        self.setup_ui()
        self.load_sample_frames()
        
    def setup_detector(self):
        """Setup the CustomYOLOSprocketDetector"""
        try:
            from custom_yolo_detector import CustomYOLOSprocketDetector
            self.detector = CustomYOLOSprocketDetector()
            logger.info("CustomYOLOSprocketDetector initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize detector: {e}")
            self.detector = None
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Left panel for controls
        control_frame = ttk.Frame(main_frame, padding="5")
        control_frame.grid(row=0, column=0, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Right panel for preview
        preview_frame = ttk.Frame(main_frame, padding="5")
        preview_frame.grid(row=0, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(1, weight=1)
        
        self.setup_controls(control_frame)
        self.setup_preview(preview_frame)
        
    def setup_controls(self, parent):
        """Setup control panel"""
        # File operations
        file_frame = ttk.LabelFrame(parent, text="File Operations", padding="5")
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(file_frame, text="Load Sample Frames", 
                  command=self.load_sample_frames_dialog).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(file_frame, text="Save Config", 
                  command=self.save_config).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(file_frame, text="Load Config", 
                  command=self.load_config_dialog).pack(side=tk.LEFT)
        
        # Frame navigation
        nav_frame = ttk.LabelFrame(parent, text="Frame Navigation", padding="5")
        nav_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.frame_scale = ttk.Scale(nav_frame, from_=0, to=0, variable=self.frame_index_var,
                                    orient=tk.HORIZONTAL, command=self.on_frame_change)
        self.frame_scale.pack(fill=tk.X, pady=(0, 5))
        
        self.frame_label = ttk.Label(nav_frame, text="Frame: 0 / 0")
        self.frame_label.pack()
        
        # Frame processing controls
        crop_frame = ttk.LabelFrame(parent, text="Crop Settings", padding="5")
        crop_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.create_slider(crop_frame, "Crop Left:", self.crop_left_var, 0, 500, self.on_crop_change)
        self.create_slider(crop_frame, "Crop Top:", self.crop_top_var, -600, 600, self.on_crop_change)
        
        # Fixed output dimensions
        ttk.Separator(crop_frame, orient='horizontal').pack(fill='x', pady=5)
        ttk.Label(crop_frame, text="Fixed Output Dimensions:", font=('TkDefaultFont', 9, 'bold')).pack()
        
        self.fixed_width_var = tk.IntVar(value=self.config["frame_processing"].get("fixed_output_width", 1600))
        self.fixed_height_var = tk.IntVar(value=self.config["frame_processing"].get("fixed_output_height", 1200))
        
        self.create_slider(crop_frame, "Output Width:", self.fixed_width_var, 800, 3000, self.on_crop_change)
        self.create_slider(crop_frame, "Output Height:", self.fixed_height_var, 600, 2000, self.on_crop_change)
        
        # Sprocket detection controls
        sprocket_frame = ttk.LabelFrame(parent, text="Sprocket Detection", padding="5")
        sprocket_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.create_slider(sprocket_frame, "Min Area:", self.min_area_var, 15, 5000, self.on_detection_change)
        self.create_slider(sprocket_frame, "Max Area:", self.max_area_var, 100, 50000, self.on_detection_change)
        self.create_slider(sprocket_frame, "Min Aspect:", self.min_aspect_var, 0.01, 1.0, self.on_detection_change, resolution=0.01)
        self.create_slider(sprocket_frame, "Max Aspect:", self.max_aspect_var, 0.1, 3.0, self.on_detection_change, resolution=0.01)
        self.create_slider(sprocket_frame, "Left Region:", self.left_region_var, 0.1, 0.8, self.on_detection_change, resolution=0.01)
        self.create_slider(sprocket_frame, "Confidence:", self.confidence_var, 0.1, 1.0, self.on_detection_change, resolution=0.01)
        self.create_slider(sprocket_frame, "IOU Threshold:", self.iou_var, 0.1, 1.0, self.on_detection_change, resolution=0.01)
        
        # Action buttons
        action_frame = ttk.Frame(parent)
        action_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(action_frame, text="Reset to Defaults", 
                  command=self.reset_to_defaults).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(action_frame, text="Apply & Test", 
                  command=self.apply_and_test).pack(fill=tk.X)
        
    def create_slider(self, parent, label, variable, from_, to, command, resolution=1):
        """Create a labeled slider"""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        
        label_widget = ttk.Label(frame, text=label, width=12)
        label_widget.pack(side=tk.LEFT)
        
        # Use tk.Scale for decimal precision, ttk.Scale for integers
        if resolution != 1:
            scale = tk.Scale(frame, from_=from_, to=to, variable=variable,
                           orient=tk.HORIZONTAL, command=command,
                           resolution=resolution, showvalue=0, length=200)
        else:
            scale = ttk.Scale(frame, from_=from_, to=to, variable=variable,
                             orient=tk.HORIZONTAL, command=command)
        
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 5))
        
        value_label = ttk.Label(frame, text=f"{variable.get():.2f}" if resolution != 1 else f"{variable.get()}", width=8)
        value_label.pack(side=tk.RIGHT)
        
        # Update value label when variable changes
        def update_label(*args):
            if resolution != 1:
                value_label.config(text=f"{variable.get():.2f}")
            else:
                value_label.config(text=f"{variable.get()}")
        
        variable.trace_add('write', update_label)
        
    def setup_preview(self, parent):
        """Setup preview panel"""
        # Preview controls
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(control_frame, text="Previous Frame", 
                  command=self.previous_frame).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="Next Frame", 
                  command=self.next_frame).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="Refresh Preview", 
                  command=self.update_preview).pack(side=tk.LEFT, padx=(5, 0))
        
        # Preview canvas
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(canvas_frame, bg='black')
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Scrollbars for canvas
        v_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        v_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.canvas.configure(yscrollcommand=v_scrollbar.set)
        
        h_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        h_scrollbar.grid(row=1, column=0, sticky=(tk.W, tk.E))
        self.canvas.configure(xscrollcommand=h_scrollbar.set)
        
        # Status bar
        self.status_label = ttk.Label(parent, text="Load sample frames to begin", relief=tk.SUNKEN)
        self.status_label.pack(fill=tk.X, pady=(10, 0))
        
    def load_sample_frames(self):
        """Load sample frames from Input directory"""
        input_dir = Path(self.config["paths"]["input_directory"])
        if not input_dir.exists():
            self.status_label.config(text="Input directory not found")
            return
        
        # Get frame files
        frame_files = sorted(list(input_dir.glob("frame_*.png")))
        frame_files = [f for f in frame_files if 'detection' not in f.name and 'improved' not in f.name]
        
        if not frame_files:
            self.status_label.config(text="No frame files found in Input directory")
            return
        
        # Load up to 20 sample frames for performance
        sample_count = min(20, len(frame_files))
        step = max(1, len(frame_files) // sample_count)
        
        self.sample_frames = []
        for i in range(0, len(frame_files), step):
            if len(self.sample_frames) >= sample_count:
                break
            frame_path = frame_files[i]
            frame = cv2.imread(str(frame_path))
            if frame is not None:
                self.sample_frames.append((str(frame_path), frame))
        
        if self.sample_frames:
            self.frame_scale.configure(to=len(self.sample_frames) - 1)
            self.frame_index_var.set(0)
            self.update_frame_label()
            self.update_preview()
            self.status_label.config(text=f"Loaded {len(self.sample_frames)} sample frames")
        else:
            self.status_label.config(text="Failed to load sample frames")
    
    def load_sample_frames_dialog(self):
        """Load sample frames from a selected directory"""
        directory = filedialog.askdirectory(title="Select directory with frame images")
        if directory:
            old_input_dir = self.config["paths"]["input_directory"]
            self.config["paths"]["input_directory"] = directory
            self.load_sample_frames()
            if not self.sample_frames:
                self.config["paths"]["input_directory"] = old_input_dir
    
    def detect_sprocket(self, image):
        """
        Detect sprocket using CustomYOLOSprocketDetector
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            tuple: (x, y, w, h) of detected sprocket or None
        """
        if self.detector is None:
            return None
        
        try:
            # Update detector config with current UI values
            self.detector.config["sprocket_detection"]["min_area"] = self.min_area_var.get()
            self.detector.config["sprocket_detection"]["max_area"] = self.max_area_var.get()
            self.detector.config["sprocket_detection"]["min_aspect_ratio"] = self.min_aspect_var.get()
            self.detector.config["sprocket_detection"]["max_aspect_ratio"] = self.max_aspect_var.get()
            self.detector.config["sprocket_detection"]["left_region_width"] = self.left_region_var.get()
            self.detector.config["sprocket_detection"]["confidence_threshold"] = self.confidence_var.get()
            self.detector.config["sprocket_detection"]["iou_threshold"] = self.iou_var.get()
            
            # Update detector thresholds
            self.detector.confidence_threshold = self.confidence_var.get()
            self.detector.iou_threshold = self.iou_var.get()
            
            # Use YOLO detection first
            bbox = self.detector.detect_sprocket_yolo(image)
            if bbox:
                return bbox
            
            # Fallback to OpenCV if YOLO fails
            return self.detector.detect_sprocket_opencv_fallback(image)
            
        except Exception as e:
            logger.error(f"Error in sprocket detection: {e}")
            return None
    
    def apply_crop_processing(self, image):
        """Apply current crop settings to an image"""
        if image is None:
            return None
        
        original_height, original_width = image.shape[:2]
        
        # Try to detect sprocket using detector
        sprocket_bbox = self.detect_sprocket(image)
        
        if sprocket_bbox:
            x, y, w, h = sprocket_bbox
            
            # Get fixed output dimensions
            fixed_width = self.fixed_width_var.get() if self.fixed_width_var else 1600
            fixed_height = self.fixed_height_var.get() if self.fixed_height_var else 1200
            
            # Horizontal cropping: start from sprocket right edge + offset, extend by fixed width
            crop_left_px = max(0, x + w + self.crop_left_var.get())
            crop_right_px = min(original_width, crop_left_px + fixed_width)
            
            # Vertical cropping: use sprocket center as reference point
            # crop_top offset can be negative (crop above sprocket) or positive (crop below sprocket)
            sprocket_center_y = y + h // 2
            crop_top_px = max(0, sprocket_center_y + self.crop_top_var.get())
            crop_bottom_px = min(original_height, crop_top_px + fixed_height)
            
            # Draw sprocket detection on original
            preview_image = image.copy()
            cv2.rectangle(preview_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            detection_method = "YOLO" if (self.detector and self.detector.model) else "OpenCV"
            cv2.putText(preview_image, f"Sprocket ({detection_method})", (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw crop region
            cv2.rectangle(preview_image, (crop_left_px, crop_top_px), (crop_right_px, crop_bottom_px), (255, 0, 0), 2)
            cv2.putText(preview_image, f"Crop Region ({fixed_width}x{fixed_height})", (crop_left_px, crop_top_px - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Draw fixed dimension overlay
            actual_crop_width = crop_right_px - crop_left_px
            actual_crop_height = crop_bottom_px - crop_top_px
            if actual_crop_width != fixed_width or actual_crop_height != fixed_height:
                cv2.putText(preview_image, f"Will resize: {actual_crop_width}x{actual_crop_height} -> {fixed_width}x{fixed_height}", 
                           (crop_left_px, crop_bottom_px + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Create cropped version with fixed dimensions
            if crop_left_px < crop_right_px and crop_top_px < crop_bottom_px:
                temp_cropped = image[crop_top_px:crop_bottom_px, crop_left_px:crop_right_px]
                # Resize to fixed dimensions
                cropped = cv2.resize(temp_cropped, (fixed_width, fixed_height))
            else:
                # Fallback if crop region is invalid - create black image with fixed dimensions
                cropped = np.zeros((fixed_height, fixed_width, 3), dtype=np.uint8)
                
        else:
            # No sprocket detected, show original with warning
            preview_image = image.copy()
            detection_method = "YOLO" if (self.detector and self.detector.model) else "OpenCV"
            cv2.putText(preview_image, f"No Sprocket Detected ({detection_method})", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cropped = image
        
        return preview_image, cropped
    
    def update_preview(self):
        """Update the preview with current settings"""
        if not self.sample_frames:
            return
        
        frame_path, original_frame = self.sample_frames[self.current_frame_index]
        
        # Apply processing
        result = self.apply_crop_processing(original_frame)
        if result is None:
            return
        
        preview_image, cropped_image = result
        
        # Create side-by-side display
        preview_height, preview_width = preview_image.shape[:2]
        cropped_height, cropped_width = cropped_image.shape[:2]
        
        # Scale images to fit display
        max_height = 600
        if preview_height > max_height:
            scale = max_height / preview_height
            new_preview_width = int(preview_width * scale)
            new_preview_height = int(preview_height * scale)
            preview_image = cv2.resize(preview_image, (new_preview_width, new_preview_height))
            
        if cropped_height > max_height:
            scale = max_height / cropped_height
            new_cropped_width = int(cropped_width * scale)
            new_cropped_height = int(cropped_height * scale)
            cropped_image = cv2.resize(cropped_image, (new_cropped_width, new_cropped_height))
        
        # Create combined image
        preview_h, preview_w = preview_image.shape[:2]
        cropped_h, cropped_w = cropped_image.shape[:2]
        
        max_h = max(preview_h, cropped_h)
        total_w = preview_w + cropped_w + 20  # 20px gap
        
        combined = np.zeros((max_h, total_w, 3), dtype=np.uint8)
        
        # Place images
        combined[0:preview_h, 0:preview_w] = preview_image
        combined[0:cropped_h, preview_w + 20:preview_w + 20 + cropped_w] = cropped_image
        
        # Add labels
        cv2.putText(combined, "Original with Detection", (10, max_h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(combined, "Cropped Result", (preview_w + 30, max_h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add frame info
        frame_info = f"Frame {self.current_frame_index + 1}/{len(self.sample_frames)}"
        cv2.putText(combined, frame_info, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Convert to PhotoImage and display
        combined_rgb = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(combined_rgb)
        self.photo = ImageTk.PhotoImage(image_pil)
        
        # Update canvas
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        
        # Update status with detection info
        sprocket_bbox = self.detect_sprocket(original_frame)
        detection_method = "YOLO" if (self.detector and self.detector.model) else "OpenCV"
        detection_status = f"Sprocket DETECTED ({detection_method})" if sprocket_bbox else f"NO sprocket detected ({detection_method})"
        
        self.status_label.config(text=f"Frame: {Path(frame_path).name} | "
                                     f"Original: {preview_width}x{preview_height} | "
                                     f"Cropped: {cropped_width}x{cropped_height} | "
                                     f"{detection_status}")
        
        # Force UI update
        self.root.update_idletasks()
    
    def on_frame_change(self, value):
        """Handle frame navigation slider change"""
        self.current_frame_index = int(float(value))
        self.update_frame_label()
        self.update_preview()
    
    def on_crop_change(self, value=None):
        """Handle crop setting changes"""
        self.update_preview()
    
    def on_detection_change(self, value=None):
        """Handle sprocket detection setting changes"""
        self.update_preview()
    
    def update_frame_label(self):
        """Update frame counter label"""
        if self.sample_frames:
            self.frame_label.config(text=f"Frame: {self.current_frame_index + 1} / {len(self.sample_frames)}")
        else:
            self.frame_label.config(text="Frame: 0 / 0")
    
    def previous_frame(self):
        """Go to previous frame"""
        if self.sample_frames and self.current_frame_index > 0:
            self.current_frame_index -= 1
            self.frame_index_var.set(self.current_frame_index)
            self.update_frame_label()
            self.update_preview()
    
    def next_frame(self):
        """Go to next frame"""
        if self.sample_frames and self.current_frame_index < len(self.sample_frames) - 1:
            self.current_frame_index += 1
            self.frame_index_var.set(self.current_frame_index)
            self.update_frame_label()
            self.update_preview()
    
    def save_config(self):
        """Save current configuration to file"""
        # Update config with current values
        self.config["frame_processing"]["crop_left"] = self.crop_left_var.get()
        self.config["frame_processing"]["crop_top"] = self.crop_top_var.get()
        
        # Update fixed output dimensions
        if self.fixed_width_var and self.fixed_height_var:
            self.config["frame_processing"]["fixed_output_width"] = self.fixed_width_var.get()
            self.config["frame_processing"]["fixed_output_height"] = self.fixed_height_var.get()
        
        self.config["sprocket_detection"]["min_area"] = self.min_area_var.get()
        self.config["sprocket_detection"]["max_area"] = self.max_area_var.get()
        self.config["sprocket_detection"]["min_aspect_ratio"] = self.min_aspect_var.get()
        self.config["sprocket_detection"]["max_aspect_ratio"] = self.max_aspect_var.get()
        self.config["sprocket_detection"]["left_region_width"] = self.left_region_var.get()
        self.config["sprocket_detection"]["confidence_threshold"] = self.confidence_var.get()
        self.config["sprocket_detection"]["iou_threshold"] = self.iou_var.get()
        
        try:
            with open('config.json', 'w') as f:
                json.dump(self.config, f, indent=4)
            messagebox.showinfo("Success", "Configuration saved to config.json")
            self.status_label.config(text="Configuration saved successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration: {e}")
    
    def load_config_dialog(self):
        """Load configuration from a file"""
        file_path = filedialog.askopenfilename(
            title="Load Configuration File",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    new_config = json.load(f)
                
                self.config = new_config
                self.update_ui_from_config()
                self.update_preview()
                messagebox.showinfo("Success", f"Configuration loaded from {file_path}")
                self.status_label.config(text="Configuration loaded successfully")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load configuration: {e}")
    
    def update_ui_from_config(self):
        """Update UI controls from loaded configuration"""
        frame_proc = self.config.get("frame_processing", {})
        sprocket_det = self.config.get("sprocket_detection", {})
        
        self.crop_left_var.set(frame_proc.get("crop_left", 0))
        self.crop_top_var.set(frame_proc.get("crop_top", 0))
        
        # Update fixed dimensions if variables exist
        if self.fixed_width_var and self.fixed_height_var:
            self.fixed_width_var.set(frame_proc.get("fixed_output_width", 1600))
            self.fixed_height_var.set(frame_proc.get("fixed_output_height", 1200))
        
        self.min_area_var.set(sprocket_det.get("min_area", 1000))
        self.max_area_var.set(sprocket_det.get("max_area", 200000))
        self.min_aspect_var.set(sprocket_det.get("min_aspect_ratio", 0.3))
        self.max_aspect_var.set(sprocket_det.get("max_aspect_ratio", 2.0))
        self.left_region_var.set(sprocket_det.get("left_region_width", 0.3))
        self.confidence_var.set(sprocket_det.get("confidence_threshold", 0.3))
        self.iou_var.set(sprocket_det.get("iou_threshold", 0.5))
    
    def reset_to_defaults(self):
        """Reset all settings to default values"""
        default_config = get_default_config()
        self.config = default_config
        self.update_ui_from_config()
        self.update_preview()
        self.status_label.config(text="Settings reset to defaults")
    
    def apply_and_test(self):
        """Apply current settings and run a test"""
        self.save_config()
        
        # Show message about running test
        result = messagebox.askyesno(
            "Apply & Test", 
            "Configuration saved! Would you like to run the YOLO detector on a few test frames to see the results?"
        )
        
        if result:
            self.run_test_processing()
    
    def run_test_processing(self):
        """Run test processing on current frame"""
        if not self.sample_frames:
            messagebox.showwarning("Warning", "No sample frames loaded")
            return
        
        try:
            # Import and run the custom YOLO detector on current frame
            from custom_yolo_detector import CustomYOLOSprocketDetector
            
            frame_path, _ = self.sample_frames[self.current_frame_index]
            
            # Create detector (model will be automatically initialized)
            detector = CustomYOLOSprocketDetector()
            
            # Check if model was successfully loaded
            if detector.model is None:
                messagebox.showerror("Error", "Failed to initialize YOLO model for testing")
                return
            
            # Process just the current frame
            output_dir = Path("test_output")
            output_dir.mkdir(exist_ok=True)
            
            success = detector.process_frame(Path(frame_path), output_dir)
            
            if success:
                processed_path = output_dir / Path(frame_path).name
                if processed_path.exists():
                    messagebox.showinfo("Success", f"Test processing complete!\nOutput saved to: {processed_path}")
                    self.status_label.config(text="Test processing completed successfully")
                    
                    # Offer to open the output directory
                    result = messagebox.askyesno("Open Output?", "Would you like to open the test output directory?")
                    if result:
                        import os
                        os.startfile(str(output_dir))
                else:
                    messagebox.showwarning("Warning", "Processing completed but output file not found")
            else:
                messagebox.showerror("Error", "Test processing failed")
                
        except ImportError:
            messagebox.showerror("Error", "Could not import custom_yolo_detector module")
        except Exception as e:
            messagebox.showerror("Error", f"Test processing failed: {e}")
            logger.error(f"Test processing error: {e}")

def main():
    """Main function"""
    root = tk.Tk()
    app = ConfigGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()