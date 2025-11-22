#!/usr/bin/env python3
"""
Create YOLO dataset for sprocket detection
This script creates a labeling interface and prepares data for YOLO training
"""

import os
import cv2
import json
import random
import shutil
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import numpy as np
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SprocketLabeler:
    def __init__(self, root):
        self.root = root
        self.root.title("Sprocket Labeling Tool for YOLO Training")
        self.root.geometry("1600x1000")
        
        # Initialize variables
        self.current_image_path = None
        self.current_image = None
        self.display_image = None
        self.canvas_width = 1200
        self.canvas_height = 900
        self.scale_factor = 1.0
        
        # Bounding box variables
        self.bbox_start = None
        self.bbox_end = None
        self.current_bbox = None
        self.bboxes = []  # List of (x1, y1, x2, y2) in image coordinates
        
        # Editing variables
        self.selected_bbox_idx = None
        self.hover_bbox_idx = None
        self.is_moving = False
        self.is_resizing = False
        self.resize_corner = None
        self.move_offset = (0, 0)
        self.handle_size = 8
        
        # Dataset paths
        self.input_dir = Path("yolo_training_data")
        self.output_dir = Path("yolo_dataset")
        self.images_dir = self.output_dir / "images"
        self.labels_dir = self.output_dir / "labels"
        
        # Image list
        self.image_files = list(self.input_dir.glob("*.png"))
        self.current_index = 0
        
        # Create output directories
        self.create_directories()
        
        # Setup UI
        self.setup_ui()
        
        # Load first image
        if self.image_files:
            self.load_image(0)
    
    def create_directories(self):
        """Create necessary directories for YOLO dataset"""
        self.output_dir.mkdir(exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)
        self.labels_dir.mkdir(exist_ok=True)
        
        # Create train/val subdirectories
        (self.images_dir / "train").mkdir(exist_ok=True)
        (self.images_dir / "val").mkdir(exist_ok=True)
        (self.labels_dir / "train").mkdir(exist_ok=True)
        (self.labels_dir / "val").mkdir(exist_ok=True)
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel for image display
        left_panel = ttk.Frame(main_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Canvas for image display
        self.canvas = tk.Canvas(left_panel, width=self.canvas_width, height=self.canvas_height, bg='gray')
        self.canvas.pack(pady=5)
        
        # Bind mouse events for bounding box drawing
        self.canvas.bind("<Button-1>", self.on_mouse_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)
        self.canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas.bind("<Button-3>", self.on_right_click)  # Right-click to delete
        
        # Bind keyboard shortcuts
        self.root.bind("<KeyPress-s>", lambda e: self.save_annotations())
        self.root.bind("<KeyPress-n>", lambda e: self.next_image())
        self.root.bind("<KeyPress-p>", lambda e: self.previous_image())
        
        # Right panel for controls
        right_panel = ttk.Frame(main_frame, width=300)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # Instructions
        instructions = ttk.Label(right_panel, text="Instructions:\n1. Click and drag to draw bounding box\n2. Click box to select (blue)\n3. Drag box to move\n4. Drag corners to resize\n5. Right-click to delete\n6. Multiple sprockets can be labeled\n\nHotkeys: S=Save, N=Next, P=Previous", 
                               wraplength=280, justify=tk.LEFT)
        instructions.pack(pady=10)
        
        # Current image info
        self.info_label = ttk.Label(right_panel, text="Image: 0/0")
        self.info_label.pack(pady=5)
        
        # Bounding boxes list
        ttk.Label(right_panel, text="Bounding Boxes:").pack(pady=(10, 5))
        
        # Frame for listbox and scrollbar
        bbox_frame = ttk.Frame(right_panel)
        bbox_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.bbox_listbox = tk.Listbox(bbox_frame, height=6)
        scrollbar = ttk.Scrollbar(bbox_frame, orient=tk.VERTICAL, command=self.bbox_listbox.yview)
        self.bbox_listbox.config(yscrollcommand=scrollbar.set)
        
        self.bbox_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Delete selected bounding box
        ttk.Button(right_panel, text="Delete Selected", command=self.delete_selected_bbox).pack(pady=5)
        
        # Clear all bounding boxes
        ttk.Button(right_panel, text="Clear All", command=self.clear_all_bboxes).pack(pady=5)
        
        # Save annotations
        ttk.Button(right_panel, text="Save Annotations", command=self.save_annotations).pack(pady=10)
        
        # Navigation buttons
        nav_frame = ttk.Frame(right_panel)
        nav_frame.pack(pady=10)
        
        ttk.Button(nav_frame, text="Previous", command=self.previous_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(nav_frame, text="Next", command=self.next_image).pack(side=tk.LEFT, padx=5)
        
        # Auto-save checkbox
        self.auto_save_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(right_panel, text="Auto-save on navigation", variable=self.auto_save_var).pack(pady=5)
        
        # Generate dataset button
        ttk.Button(right_panel, text="Generate YOLO Dataset", command=self.generate_dataset).pack(pady=10)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(right_panel, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # Status label
        self.status_label = ttk.Label(right_panel, text="Ready")
        self.status_label.pack(pady=5)
    
    def load_image(self, index):
        """Load image at given index"""
        if not self.image_files or index < 0 or index >= len(self.image_files):
            return
        
        self.current_index = index
        self.current_image_path = self.image_files[index]
        
        # Load image
        self.current_image = cv2.imread(str(self.current_image_path))
        if self.current_image is None:
            logger.error(f"Failed to load image: {self.current_image_path}")
            return
        
        # Convert BGR to RGB
        self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        
        # Calculate scale factor to fit in canvas
        h, w = self.current_image.shape[:2]
        scale_w = self.canvas_width / w
        scale_h = self.canvas_height / h
        self.scale_factor = min(scale_w, scale_h)
        
        # Resize image for display
        new_w = int(w * self.scale_factor)
        new_h = int(h * self.scale_factor)
        self.display_image = cv2.resize(self.current_image, (new_w, new_h))
        
        # Convert to PIL format for display
        pil_image = Image.fromarray(self.display_image)
        self.photo = ImageTk.PhotoImage(pil_image)
        
        # Clear canvas and display image
        self.canvas.delete("all")
        self.canvas.create_image(self.canvas_width//2, self.canvas_height//2, image=self.photo)
        
        # Load existing annotations
        self.load_annotations()
        
        # Update UI
        self.update_info()
        self.update_bbox_list()
        self.draw_bboxes()
    
    def load_annotations(self):
        """Load existing annotations for current image"""
        self.bboxes = []
        
        # Check if annotation file exists
        image_name = self.current_image_path.stem
        label_file = self.labels_dir / f"{image_name}.txt"
        
        if label_file.exists():
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            # YOLO format: class_id center_x center_y width height (normalized)
                            class_id, cx, cy, w, h = map(float, parts)
                            
                            # Convert to image coordinates
                            img_h, img_w = self.current_image.shape[:2]
                            x1 = int((cx - w/2) * img_w)
                            y1 = int((cy - h/2) * img_h)
                            x2 = int((cx + w/2) * img_w)
                            y2 = int((cy + h/2) * img_h)
                            
                            self.bboxes.append((x1, y1, x2, y2))
            except Exception as e:
                logger.error(f"Error loading annotations: {e}")
    
    def save_annotations(self):
        """Save current annotations to YOLO format"""
        if not self.current_image_path or self.current_image is None:
            return
        
        # Create annotation file
        image_name = self.current_image_path.stem
        label_file = self.labels_dir / f"{image_name}.txt"
        
        try:
            with open(label_file, 'w') as f:
                img_h, img_w = self.current_image.shape[:2]
                
                for x1, y1, x2, y2 in self.bboxes:
                    # Convert to YOLO format (normalized)
                    center_x = (x1 + x2) / 2 / img_w
                    center_y = (y1 + y2) / 2 / img_h
                    width = (x2 - x1) / img_w
                    height = (y2 - y1) / img_h
                    
                    # Class 0 for sprocket
                    f.write(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
            
            self.status_label.config(text=f"Saved annotations for {image_name}")
            logger.info(f"Saved annotations for {image_name}")
            
        except Exception as e:
            logger.error(f"Error saving annotations: {e}")
            messagebox.showerror("Error", f"Failed to save annotations: {e}")
    
    def canvas_to_image_coords(self, canvas_x, canvas_y):
        """Convert canvas coordinates to image coordinates"""
        if self.display_image is None:
            return None, None
        
        canvas_center_x = self.canvas_width // 2
        canvas_center_y = self.canvas_height // 2
        img_h, img_w = self.display_image.shape[:2]
        img_start_x = canvas_center_x - img_w // 2
        img_start_y = canvas_center_y - img_h // 2
        
        rel_x = canvas_x - img_start_x
        rel_y = canvas_y - img_start_y
        
        orig_x = int(rel_x / self.scale_factor)
        orig_y = int(rel_y / self.scale_factor)
        
        return orig_x, orig_y
    
    def image_to_canvas_coords(self, img_x, img_y):
        """Convert image coordinates to canvas coordinates"""
        if self.display_image is None:
            return None, None
        
        canvas_center_x = self.canvas_width // 2
        canvas_center_y = self.canvas_height // 2
        img_h, img_w = self.display_image.shape[:2]
        img_start_x = canvas_center_x - img_w // 2
        img_start_y = canvas_center_y - img_h // 2
        
        canvas_x = img_start_x + int(img_x * self.scale_factor)
        canvas_y = img_start_y + int(img_y * self.scale_factor)
        
        return canvas_x, canvas_y
    
    def get_bbox_at_point(self, canvas_x, canvas_y):
        """Get the index of bbox containing the point, or None"""
        img_x, img_y = self.canvas_to_image_coords(canvas_x, canvas_y)
        if img_x is None:
            return None
        
        for i, (x1, y1, x2, y2) in enumerate(self.bboxes):
            if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                return i
        return None
    
    def get_resize_corner(self, canvas_x, canvas_y, bbox_idx):
        """Check if point is near a resize corner of the bbox"""
        if bbox_idx is None or bbox_idx >= len(self.bboxes):
            return None
        
        x1, y1, x2, y2 = self.bboxes[bbox_idx]
        cx1, cy1 = self.image_to_canvas_coords(x1, y1)
        cx2, cy2 = self.image_to_canvas_coords(x2, y2)
        
        h = self.handle_size
        
        # Check each corner
        if abs(canvas_x - cx1) <= h and abs(canvas_y - cy1) <= h:
            return 'tl'  # Top-left
        elif abs(canvas_x - cx2) <= h and abs(canvas_y - cy1) <= h:
            return 'tr'  # Top-right
        elif abs(canvas_x - cx1) <= h and abs(canvas_y - cy2) <= h:
            return 'bl'  # Bottom-left
        elif abs(canvas_x - cx2) <= h and abs(canvas_y - cy2) <= h:
            return 'br'  # Bottom-right
        
        return None
    
    def on_mouse_move(self, event):
        """Handle mouse movement for hover effects"""
        if not self.is_moving and not self.is_resizing and self.bbox_start is None:
            # Update hover state
            hover_idx = self.get_bbox_at_point(event.x, event.y)
            if hover_idx != self.hover_bbox_idx:
                self.hover_bbox_idx = hover_idx
                self.draw_bboxes()
    
    def on_right_click(self, event):
        """Handle right-click to delete bbox"""
        bbox_idx = self.get_bbox_at_point(event.x, event.y)
        if bbox_idx is not None:
            del self.bboxes[bbox_idx]
            self.selected_bbox_idx = None
            self.hover_bbox_idx = None
            self.update_bbox_list()
            self.draw_bboxes()
    
    def on_mouse_press(self, event):
        """Handle mouse press for starting bounding box"""
        # Check if clicking on existing bbox
        clicked_bbox = self.get_bbox_at_point(event.x, event.y)
        
        if clicked_bbox is not None:
            self.selected_bbox_idx = clicked_bbox
            
            # Check if clicking on resize handle
            corner = self.get_resize_corner(event.x, event.y, clicked_bbox)
            if corner:
                self.is_resizing = True
                self.resize_corner = corner
            else:
                # Start moving the bbox
                self.is_moving = True
                img_x, img_y = self.canvas_to_image_coords(event.x, event.y)
                bbox = self.bboxes[clicked_bbox]
                self.move_offset = (img_x - bbox[0], img_y - bbox[1])
            
            self.draw_bboxes()
        else:
            # Start drawing new bbox
            self.selected_bbox_idx = None
            self.bbox_start = (event.x, event.y)
            self.current_bbox = None
    
    def on_mouse_drag(self, event):
        """Handle mouse drag for drawing, moving, or resizing bounding box"""
        if self.is_moving and self.selected_bbox_idx is not None:
            # Moving existing bbox
            img_x, img_y = self.canvas_to_image_coords(event.x, event.y)
            if img_x is None:
                return
            
            bbox = self.bboxes[self.selected_bbox_idx]
            old_w = bbox[2] - bbox[0]
            old_h = bbox[3] - bbox[1]
            
            new_x1 = img_x - self.move_offset[0]
            new_y1 = img_y - self.move_offset[1]
            new_x2 = new_x1 + old_w
            new_y2 = new_y1 + old_h
            
            # Keep within image bounds
            img_h, img_w = self.current_image.shape[:2]
            new_x1 = max(0, min(new_x1, img_w - old_w))
            new_y1 = max(0, min(new_y1, img_h - old_h))
            new_x2 = new_x1 + old_w
            new_y2 = new_y1 + old_h
            
            self.bboxes[self.selected_bbox_idx] = (new_x1, new_y1, new_x2, new_y2)
            self.update_bbox_list()
            self.draw_bboxes()
            
        elif self.is_resizing and self.selected_bbox_idx is not None:
            # Resizing existing bbox
            img_x, img_y = self.canvas_to_image_coords(event.x, event.y)
            if img_x is None:
                return
            
            bbox = list(self.bboxes[self.selected_bbox_idx])
            
            if self.resize_corner == 'tl':  # Top-left
                bbox[0], bbox[1] = img_x, img_y
            elif self.resize_corner == 'tr':  # Top-right
                bbox[2], bbox[1] = img_x, img_y
            elif self.resize_corner == 'bl':  # Bottom-left
                bbox[0], bbox[3] = img_x, img_y
            elif self.resize_corner == 'br':  # Bottom-right
                bbox[2], bbox[3] = img_x, img_y
            
            # Ensure valid bbox (min 10x10 pixels)
            if bbox[2] - bbox[0] > 10 and bbox[3] - bbox[1] > 10:
                # Ensure proper order
                x1, x2 = min(bbox[0], bbox[2]), max(bbox[0], bbox[2])
                y1, y2 = min(bbox[1], bbox[3]), max(bbox[1], bbox[3])
                
                # Keep within image bounds
                img_h, img_w = self.current_image.shape[:2]
                x1, x2 = max(0, x1), min(img_w, x2)
                y1, y2 = max(0, y1), min(img_h, y2)
                
                self.bboxes[self.selected_bbox_idx] = (x1, y1, x2, y2)
                self.update_bbox_list()
                self.draw_bboxes()
            
        elif self.bbox_start:
            # Drawing new bbox
            # Remove previous temporary bbox
            if self.current_bbox:
                self.canvas.delete(self.current_bbox)
            
            # Draw current bbox
            x1, y1 = self.bbox_start
            x2, y2 = event.x, event.y
            self.current_bbox = self.canvas.create_rectangle(x1, y1, x2, y2, outline='red', width=2)
    
    def on_mouse_release(self, event):
        """Handle mouse release for finishing bounding box"""
        if self.is_moving:
            self.is_moving = False
            
        elif self.is_resizing:
            self.is_resizing = False
            
        elif self.bbox_start:
            x1, y1 = self.bbox_start
            x2, y2 = event.x, event.y
            
            # Ensure x1,y1 is top-left and x2,y2 is bottom-right
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            
            # Convert canvas coordinates to image coordinates
            orig_x1, orig_y1 = self.canvas_to_image_coords(x1, y1)
            orig_x2, orig_y2 = self.canvas_to_image_coords(x2, y2)
            
            if orig_x1 is not None and orig_x2 is not None:
                # Ensure bbox is within image bounds
                img_h, img_w = self.current_image.shape[:2]
                orig_x1 = max(0, min(orig_x1, img_w))
                orig_y1 = max(0, min(orig_y1, img_h))
                orig_x2 = max(0, min(orig_x2, img_w))
                orig_y2 = max(0, min(orig_y2, img_h))
                
                # Add bbox if it has minimum size
                if abs(orig_x2 - orig_x1) > 5 and abs(orig_y2 - orig_y1) > 5:
                    self.bboxes.append((orig_x1, orig_y1, orig_x2, orig_y2))
                    self.selected_bbox_idx = len(self.bboxes) - 1
                    self.update_bbox_list()
                    self.draw_bboxes()
        
        self.bbox_start = None
        self.current_bbox = None
    
    def draw_bboxes(self):
        """Draw all bounding boxes on canvas"""
        # Remove existing bbox drawings
        self.canvas.delete("bbox")
        
        if self.display_image is None:
            return
        
        # Draw each bbox
        for i, (x1, y1, x2, y2) in enumerate(self.bboxes):
            # Convert image coordinates to canvas coordinates
            canvas_x1, canvas_y1 = self.image_to_canvas_coords(x1, y1)
            canvas_x2, canvas_y2 = self.image_to_canvas_coords(x2, y2)
            
            # Determine color based on state
            if i == self.selected_bbox_idx:
                outline = 'blue'
                width = 3
            elif i == self.hover_bbox_idx:
                outline = 'yellow'
                width = 3
            else:
                outline = 'green'
                width = 2
            
            # Draw bbox
            self.canvas.create_rectangle(canvas_x1, canvas_y1, canvas_x2, canvas_y2, 
                                       outline=outline, width=width, tags="bbox")
            
            # Draw bbox number
            self.canvas.create_text(canvas_x1 + 5, canvas_y1 + 15, text=str(i+1), 
                                  fill=outline, font=('Arial', 10, 'bold'), tags="bbox")
            
            # Draw resize handles if selected
            if i == self.selected_bbox_idx:
                h = self.handle_size // 2
                # Top-left
                self.canvas.create_rectangle(canvas_x1 - h, canvas_y1 - h, 
                                           canvas_x1 + h, canvas_y1 + h,
                                           fill='blue', outline='white', tags="bbox")
                # Top-right
                self.canvas.create_rectangle(canvas_x2 - h, canvas_y1 - h, 
                                           canvas_x2 + h, canvas_y1 + h,
                                           fill='blue', outline='white', tags="bbox")
                # Bottom-left
                self.canvas.create_rectangle(canvas_x1 - h, canvas_y2 - h, 
                                           canvas_x1 + h, canvas_y2 + h,
                                           fill='blue', outline='white', tags="bbox")
                # Bottom-right
                self.canvas.create_rectangle(canvas_x2 - h, canvas_y2 - h, 
                                           canvas_x2 + h, canvas_y2 + h,
                                           fill='blue', outline='white', tags="bbox")
    
    def update_bbox_list(self):
        """Update bounding box list display"""
        self.bbox_listbox.delete(0, tk.END)
        for i, (x1, y1, x2, y2) in enumerate(self.bboxes):
            w = x2 - x1
            h = y2 - y1
            self.bbox_listbox.insert(tk.END, f"{i+1}: ({x1},{y1}) {w}x{h}")
    
    def delete_selected_bbox(self):
        """Delete selected bounding box"""
        selection = self.bbox_listbox.curselection()
        if selection:
            index = selection[0]
            del self.bboxes[index]
            self.update_bbox_list()
            self.draw_bboxes()
    
    def clear_all_bboxes(self):
        """Clear all bounding boxes"""
        self.bboxes = []
        self.update_bbox_list()
        self.draw_bboxes()
    
    def update_info(self):
        """Update image info display"""
        if self.image_files:
            self.info_label.config(text=f"Image: {self.current_index + 1}/{len(self.image_files)}\n{self.current_image_path.name}")
        else:
            self.info_label.config(text="No images found")
    
    def previous_image(self):
        """Load previous image"""
        if self.auto_save_var.get():
            self.save_annotations()
        
        if self.current_index > 0:
            self.load_image(self.current_index - 1)
    
    def next_image(self):
        """Load next image"""
        if self.auto_save_var.get():
            self.save_annotations()
        
        if self.current_index < len(self.image_files) - 1:
            self.load_image(self.current_index + 1)
    
    def generate_dataset(self):
        """Generate YOLO dataset from labeled images"""
        self.status_label.config(text="Generating dataset...")
        self.root.update()
        
        try:
            # Get all labeled images
            labeled_files = []
            for label_file in self.labels_dir.glob("*.txt"):
                image_file = self.input_dir / f"{label_file.stem}.png"
                if image_file.exists():
                    labeled_files.append((image_file, label_file))
            
            if not labeled_files:
                messagebox.showwarning("Warning", "No labeled images found!")
                return
            
            # Split into train/val (80/20)
            random.shuffle(labeled_files)
            split_idx = int(0.8 * len(labeled_files))
            train_files = labeled_files[:split_idx]
            val_files = labeled_files[split_idx:]
            
            # Copy files to train/val directories
            total_files = len(labeled_files)
            for i, (split_name, files) in enumerate([("train", train_files), ("val", val_files)]):
                for j, (image_file, label_file) in enumerate(files):
                    # Copy image
                    dst_image = self.images_dir / split_name / image_file.name
                    shutil.copy2(image_file, dst_image)
                    
                    # Copy label
                    dst_label = self.labels_dir / split_name / label_file.name
                    shutil.copy2(label_file, dst_label)
                    
                    # Update progress
                    progress = ((i * len(files) + j + 1) / total_files) * 100
                    self.progress_var.set(progress)
                    self.root.update()
            
            # Create data.yaml file
            yaml_content = f"""# YOLO dataset configuration
path: {self.output_dir.absolute()}  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')

# Classes
nc: 1  # number of classes
names: ['sprocket']  # class names
"""
            
            with open(self.output_dir / "data.yaml", 'w') as f:
                f.write(yaml_content)
            
            self.status_label.config(text=f"Dataset generated! Train: {len(train_files)}, Val: {len(val_files)}")
            messagebox.showinfo("Success", f"YOLO dataset generated successfully!\nTrain: {len(train_files)} images\nVal: {len(val_files)} images\nDataset saved to: {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Error generating dataset: {e}")
            messagebox.showerror("Error", f"Failed to generate dataset: {e}")
        finally:
            self.progress_var.set(0)

def main():
    """Main function to run the labeling tool"""
    # Check if input directory exists
    input_dir = Path("yolo_training_data")
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' not found!")
        print("Please make sure you have frames in the yolo_training_data directory.")
        return
    
    # Count PNG files
    png_files = list(input_dir.glob("*.png"))
    if not png_files:
        print(f"Error: No PNG files found in '{input_dir}'!")
        return
    
    print(f"Found {len(png_files)} images for labeling")
    print("Starting labeling tool...")
    
    # Create and run the application
    root = tk.Tk()
    app = SprocketLabeler(root)
    root.mainloop()

if __name__ == "__main__":
    main()