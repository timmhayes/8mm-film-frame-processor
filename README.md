# 8mm Film Frame Processor with YOLO Detection

An machine learning solution for processing digitized 8mm film frames using custom-trained YOLO models.

## Overview

This project provides a workflow for processing digitized 8mm film frames. It uses machine learning to detect sprocket holes, enabling frame alignment, cropping, and assembly of individual frames into a movie. Note that this project assumes the film has already been digitized into frame-by-frame still images.

This project provides an alternative alignment method for the project [Super8FilmScanner](https://github.com/stuartpittaway/Super8FilmScanner). That project has also been forked and expanded on at [timmhayes/Super8FilmScanner](https://github.com/timmhayes/Super8FilmScanner). The purpose of this project is to crop and assemble frames that have been captured using the latter setup.

*Example Input Frame:*
![Example Frame](yolo_training_data/frame_00001022.png)

## Features

- 🎯 **Custom YOLO Training**: Train your own sprocket detection model with labeled data
- 🖼️ **Interactive Labeling GUI**: Intuitive click-and-drag interface with move/resize capabilities
- 🚀 **Batch Processing**: Recursively process entire movie collections automatically
- 📹 **Video Creation**: Generate MP4 videos from processed frames
- ⚙️ **Visual Configuration**: GUI tool for parameter tuning with live preview
- 📊 **Detailed Statistics**: Track detection success rates and processing metrics

## Requirements

- Python 3.8 or higher
- ultralytics (YOLOv8/v11)
- opencv-python
- numpy
- Pillow
- matplotlib
- tqdm
- torch (PyTorch)
- tkinter (usually included with Python)

## Installation

1. Install Python 3.8 or higher
2. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd <repo-name>
   ```
3. Install dependencies:
   ```bash
   pip install ultralytics opencv-python numpy pillow matplotlib tqdm torch
   ```

## Complete Workflow

This repository includes a pre-trained model based on the images in `yolo_training_data`. **You can likely skip directly to Step 3: Process Frames.**

Only follow Steps 1 and 2 if the pre-existing model does not work for your footage and you need to replace the images, label your own training data, and retrain the model.

### Step 1: Label Training Data (Optional)

Create your training dataset using the interactive labeling tool. For best results, replace the files in `./yolo_training_data/` with your sample data.

```bash
python create_yolo_dataset.py
```

**GUI Features:**
- 🖱️ **Draw boxes**: Click and drag to create bounding boxes around sprockets
- 🔵 **Edit boxes**: Click to select (turns blue), drag to move, or drag corners to resize
- 🟡 **Visual feedback**: Boxes turn yellow on hover for easy identification
- ⌨️ **Keyboard shortcuts**:
  - `S` - Save annotations
  - `N` - Next image
  - `P` - Previous image
  - `D` - Delete selected box
  - `C` - Clear all boxes
- 🎯 **Right-click** to delete any box instantly
- 💾 **Auto-save** option when navigating between images

**Labeling Tips:**
- Label at least 50-100 images for good results (200+ for excellent results)
- Include variety: different lighting conditions, sprocket positions, frame conditions
- Draw tight bounding boxes around sprocket holes
- Focus on the left edge where sprockets are used for alignment
- Skip blurry or damaged frames

Once labeled, click **"Generate YOLO Dataset"** to create train/val splits (80/20).

### Step 2: Train Your Model (Optional)

Train a custom YOLO model on your labeled data:

```bash
python train_yolo_model.py
```

**Training Configuration:**
- **Model**: YOLOv8n (nano) or YOLOv11n - fast and accurate
- **Epochs**: 50 (with early stopping after 10 epochs without improvement)
- **Image Size**: 416×416 pixels
- **Batch Size**: 8 (adjust based on GPU memory)
- **Output**: `sprocket_detection/exp/weights/best.pt`

**Training Time:**
- With GPU: 10-30 minutes
- With CPU: 1-2 hours

The script will generate:
- `best.pt` - Best model weights (used for inference)
- `results.png` - Training metrics and curves
- `confusion_matrix.png` - Model performance visualization
- `val_batch0_pred.jpg` - Sample predictions

### Step 3: Process Frames

#### Single Movie Processing

Process frames from one movie directory:

```bash
python process_frames.py
```

This will:
- Load your trained model from `sprocket_detection/exp/weights/best.pt`
- Process all frames in the configured Input directory
- Detect sprockets using YOLO with high accuracy
- Align frames based on sprocket positions
- Apply cropping to remove sprocket edges
- Save processed frames to Output directory
- Generate detailed statistics

#### Batch Processing Multiple Movies

Process an entire collection of movies at once:

```bash
python batch_process_movies.py "D:\Movie Source"
```

**Features:**
- Recursively finds all folders with an `Input` subdirectory
- Processes each movie automatically
- Creates videos named after parent folders
- Skips already-processed movies (use `--no-skip-existing` to reprocess)
- Logs detailed results to `batch_processing_results.json`
- Continues processing even if individual movies fail

**Expected Folder Structure:**
```
Movie Source/
├── 01. Movie Name/
│   ├── Input/              # Source PNG frames
│   │   ├── frame_00000.png
│   │   ├── frame_00001.png
│   │   └── ...
│   ├── Output/             # Processed frames (created automatically)
│   └── 01. Movie Name.mp4  # Final video
├── 02. Another Movie/
│   ├── Input/
│   │   └── ...
│   └── 02. Another Movie.mp4
└── ...
```

**Command Options:**
```bash
# Process all movies, skip existing
python batch_process_movies.py "D:\Movie Source"

# Re-process everything
python batch_process_movies.py "D:\Movie Source" --no-skip-existing

# Use custom config
python batch_process_movies.py "D:\Movie Source" --config my_config.json
```

### Step 4: Create Videos

Videos are created automatically by the batch processor, or manually:

```bash
python create_video.py
```

**Output Formats:**
- Main video: Processed frames as MP4 (18 fps, standard 8mm frame rate)
- Comparison video: Side-by-side original and processed (optional)

### Optional: Adjust Configuration Visually

Use the GUI configuration tool to fine-tune detection parameters:

```bash
python config_gui.py
```

**Features:**
- Live preview of detection results
- Adjust confidence threshold, IOU threshold, area constraints
- Visual representation of cropping zones
- Test on multiple frames before batch processing
- Save configurations for different film types

## Project Files

### Core Processing
- **`process_frames.py`** - Main detection and frame processing engine
- **`create_video.py`** - Convert processed frames to MP4 videos
- **`batch_process_movies.py`** - Batch process multiple movie directories

### Training & Labeling
- **`create_yolo_dataset.py`** - Interactive GUI for labeling sprockets
- **`train_yolo_model.py`** - Train custom YOLO models
- **`test_yolo_model.py`** - Test trained models on sample frames
- **`create_yolo_dataset.py`** - Alternative CLI-based labeling tool

### Configuration & Tools
- **`config_gui.py`** - Visual configuration and parameter tuning tool
- **`config.json`** - Detection and processing parameters
- **`debug_single_frame.py`** - Debug individual frame processing

### Dataset Structure
```
yolo_dataset/
├── images/
│   ├── train/          # Training images (80%)
│   └── val/            # Validation images (20%)
├── labels/
│   ├── train/          # Training labels (YOLO format)
│   └── val/            # Validation labels (YOLO format)
└── data.yaml           # Dataset configuration
```

### Model Output
```
sprocket_detection/
└── exp/
    ├── weights/
    │   ├── best.pt              # Best model (used for inference)
    │   └── last.pt              # Last epoch checkpoint
    ├── results.csv              # Training metrics
    ├── results.png              # Training curves
    ├── confusion_matrix.png     # Model confusion matrix
    └── val_batch0_pred.jpg      # Sample predictions
```

## Configuration

Edit `config.json` to adjust processing parameters:

```json
{
  "sprocket_detection": {
    "confidence_threshold": 0.3,
    "iou_threshold": 0.5,
    "min_area": 1000,
    "max_area": 200000,
    "min_aspect_ratio": 0.3,
    "max_aspect_ratio": 2.0,
    "left_region_width": 0.3
  },
  "frame_processing": {
    "crop_left": 15,
    "crop_top": 0,
    "fixed_output_width": 1533,
    "fixed_output_height": 1103
  },
  "paths": {
    "input_directory": "Input",
    "output_directory": "Output"
  },
  "video_output": {
    "main_video": "output.mp4",
    "comparison_video": "output_comparison.mp4"
  }
}
```

### Key Settings

**Detection Parameters:**
- `confidence_threshold`: Minimum confidence for detections (0.0-1.0, default: 0.3)
- `iou_threshold`: Intersection over Union for overlapping detections (default: 0.5)
- `min_area`/`max_area`: Size constraints in pixels² to filter false detections
- `min_aspect_ratio`/`max_aspect_ratio`: Width/height ratio constraints
- `left_region_width`: Portion of frame to search (0.0-1.0, default: 0.3)

**Cropping Parameters:**
- `crop_left`: Horizontal offset from sprocket right edge
- `crop_top`: Vertical offset from sprocket center
- `fixed_output_width/height`: Exact output dimensions for consistent frame sizes

## How It Works

### Detection Pipeline

1. **YOLO Detection**: Custom-trained model identifies sprocket holes with confidence scores
2. **Filtering**: Applies size, aspect ratio, and position constraints to eliminate false positives
3. **Selection**: Chooses best sprocket based on left-side position and highest confidence
4. **Alignment**: Calculates crop region based on sprocket position
5. **Cropping**: Removes sprocket edges using configured crop values
6. **Resizing**: Scales to target dimensions for consistent output

### YOLO Label Format

Labels are saved in YOLO format (normalized 0-1):
```
class_id center_x center_y width height
```

Example for a sprocket:
```
0 0.15 0.50 0.08 0.12
```
- `0` = class (sprocket)
- `0.15` = center X (15% from left edge)
- `0.50` = center Y (50% from top)
- `0.08` = width (8% of image width)
- `0.12` = height (12% of image height)

## Troubleshooting

### General Troubleshooting Steps
- Check the terminal output for detailed error messages
- Verify all file paths in config.json are correct
- Ensure Python environment has all required packages
- Check that input images are valid PNG files
- Review the batch processing log file for details

### Low Detection Accuracy
- **Solution**: Label more images (aim for 200+ diverse samples)
- Check label quality - ensure tight, accurate bounding boxes
- Increase training epochs if model hasn't converged
- Lower confidence threshold in config (try 0.2-0.25)

### Training Issues
- **GPU Out of Memory**: Reduce batch size to 4 or 2
- **Slow Training**: Use smaller image size (320×320) or fewer epochs
- **Poor Results**: Ensure labels are accurate and dataset is diverse

### Batch Processing Problems
- **Model Not Found**: Ensure `sprocket_detection/exp/weights/best.pt` exists
- **Cropping Issues**: Adjust crop parameters in config.json
- **Wrong Directories**: Check folder structure matches expected format

### Labeling Tool Issues
- **Won't Start**: Check tkinter installation: `pip install tk`
- **Images Not Loading**: Verify PNG files exist in yolo_training_data directory
- **Can't Edit Boxes**: Click box first to select (turns blue)

## Tips for Best Results

1. **Diverse Training Data**: Include frames with different lighting, sprocket conditions, and content
2. **Quality Over Quantity**: 100 well-labeled images beats 300 rushed labels
3. **Test Incrementally**: Process a few frames first to verify settings
4. **Backup Originals**: Always keep original scans before processing
5. **Monitor First Movie**: Watch the first processed movie to verify quality

## License

This project is licensed under the GNU General Public License v3.0. See the `LICENSE` file for details.

