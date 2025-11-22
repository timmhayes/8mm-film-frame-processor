import json
import logging
from pathlib import Path
from typing import Dict, Any

def setup_logging(name: str = __name__) -> logging.Logger:
    """Standardized logging setup."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(name)

def get_default_config() -> Dict[str, Any]:
    """Central source of truth for default configuration."""
    return {
        "sprocket_detection": {
            "min_area": 15,
            "max_area": 1000,
            "min_aspect_ratio": 0.03,
            "max_aspect_ratio": 0.3,
            "left_region_width": 0.3,
            "confidence_threshold": 0.3,
            "iou_threshold": 0.5
        },
        "frame_processing": {
            "crop_left": 0,
            "crop_top": 0,
            "fixed_output_width": 1600,
            "fixed_output_height": 1200
        },
        "paths": {
            "input_directory": "Input",
            "output_directory": "Output"
        },
        "video_output": {
            "main_video": "8mm_yolo_processed.mp4",
            "comparison_video": "8mm_yolo_comparison.mp4"
        }
    }

def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load config with fallback to defaults."""
    path = Path(config_path)
    defaults = get_default_config()
    
    if not path.exists():
        return defaults
        
    try:
        with open(path, 'r') as f:
            user_config = json.load(f)
            # Update defaults with user values (shallow merge)
            for section, values in user_config.items():
                if section in defaults and isinstance(values, dict):
                    defaults[section].update(values)
                else:
                    defaults[section] = values
            return defaults
    except Exception as e:
        logging.getLogger(__name__).error(f"Error loading config: {e}")
        return defaults