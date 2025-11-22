import os
import json
import logging
import shutil
import time
from pathlib import Path
from typing import List, Dict, Any
import argparse
from datetime import datetime

# Import project modules directly
from custom_yolo_detector import CustomYOLOSprocketDetector
from create_video import create_video_from_frames
from utils import load_config, setup_logging

# Set up logging
logger = setup_logging(__name__)

class BatchMovieProcessor:
    def __init__(self, root_dir: str, config_file: str = "config.json", skip_existing: bool = True):
        """
        Initialize batch movie processor
        
        Args:
            root_dir: Root directory containing movie folders
            config_file: Path to configuration file
            skip_existing: Whether to skip movies that already have an output video
        """
        self.root_dir = Path(root_dir)
        self.config_file = Path(config_file)
        self.skip_existing = skip_existing
        
        # Load base configuration
        self.base_config = load_config(str(self.config_file))
        
        # Statistics
        self.stats = {
            'total_movies': 0,
            'processed_movies': 0,
            'skipped_movies': 0,
            'failed_movies': 0,
            'start_time': 0,
            'end_time': 0
        }
        
        # Results log
        self.results = []

    def find_movie_folders(self) -> List[Path]:
        """
        Find all movie folders (folders containing an 'Input' directory)
        
        Returns:
            List of Path objects for movie folders
        """
        movie_folders = []
        
        # Walk through directory tree
        for root, dirs, files in os.walk(self.root_dir):
            if "Input" in dirs:
                movie_folders.append(Path(root))
        
        return sorted(movie_folders)

    def process_movie(self, movie_folder: Path) -> Dict[str, Any]:
        """
        Process a single movie folder
        
        Args:
            movie_folder: Path to movie folder
            
        Returns:
            Dictionary with processing results
        """
        movie_name = movie_folder.name
        logger.info(f"Processing movie: {movie_name}")
        
        result = {
            'movie': movie_name,
            'path': str(movie_folder),
            'status': 'unknown',
            'detection_success': False,
            'video_success': False,
            'error': None
        }
        
        try:
            # Define paths
            input_dir = movie_folder / "Input"
            output_dir = movie_folder / "Output"
            
            # Check if output video already exists
            video_path = movie_folder / f"{movie_name}.mp4"
            if self.skip_existing and video_path.exists():
                logger.info(f"Video already exists for {movie_name}, skipping...")
                result['status'] = 'skipped'
                return result
            
            # Create output directories
            output_dir.mkdir(exist_ok=True)
            
            # Prepare config for this movie
            movie_config = self.base_config.copy()
            movie_config["paths"] = {
                "input_directory": str(input_dir),
                "output_directory": str(output_dir)
            }
            
            # Step 1: Run YOLO detection directly
            logger.info("Step 1: Running YOLO sprocket detection...")
            
            # Create detector with the specific config for this movie
            # No need to copy files or change directories!
            detector = CustomYOLOSprocketDetector(config_dict=movie_config)
            
            # Override paths manually to ensure they are absolute
            detector.process_all_frames(
                input_dir=input_dir, 
                output_dir=output_dir
            )
            
            result['detection_success'] = True

            # Step 2: Create video directly
            logger.info("Step 2: Creating video...")
            
            success = create_video_from_frames(
                input_dir=str(output_dir),
                output_video=str(video_path),
                fps=18.0
            )
            
            if success:
                result['video_success'] = True
                result['status'] = 'success'
                logger.info(f"Successfully processed {movie_name}")
            else:
                result['status'] = 'partial_success'
                result['error'] = "Video creation failed"
                logger.warning(f"Video creation failed for {movie_name}")
                
        except Exception as e:
            logger.error(f"Error processing {movie_name}: {e}")
            result['status'] = 'failed'
            result['error'] = str(e)
            import traceback
            logger.error(traceback.format_exc())
            
        return result

    def run(self):
        """Run batch processing"""
        self.stats['start_time'] = time.time()
        
        logger.info(f"Starting batch processing in {self.root_dir}")
        
        # Find movie folders
        movie_folders = self.find_movie_folders()
        self.stats['total_movies'] = len(movie_folders)
        
        logger.info(f"Found {len(movie_folders)} movies to process")
        
        # Process each movie
        for movie_folder in movie_folders:
            result = self.process_movie(movie_folder)
            self.results.append(result)
            
            if result['status'] == 'success':
                self.stats['processed_movies'] += 1
            elif result['status'] == 'skipped':
                self.stats['skipped_movies'] += 1
            else:
                self.stats['failed_movies'] += 1
                
        self.stats['end_time'] = time.time()
        self.save_report()
        self.print_summary()

    def save_report(self):
        """Save processing report"""
        report = {
            'stats': self.stats,
            'results': self.results
        }
        
        report_path = self.root_dir / "batch_processing_results.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
            
        logger.info(f"Report saved to {report_path}")

    def print_summary(self):
        """Print processing summary"""
        duration = self.stats['end_time'] - self.stats['start_time']
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = int(duration % 60)
        
        print("\n" + "="*50)
        print("BATCH PROCESSING SUMMARY")
        print("="*50)
        print(f"Total movies found: {self.stats['total_movies']}")
        print(f"Successfully processed: {self.stats['processed_movies']}")
        print(f"Skipped (already exists): {self.stats['skipped_movies']}")
        print(f"Failed: {self.stats['failed_movies']}")
        print(f"Total time: {hours}h {minutes}m {seconds}s")
        print("="*50)
        
        # Print failures
        failures = [r for r in self.results if r['status'] == 'failed']
        if failures:
            print("\nFailed Movies:")
            for f in failures:
                print(f"- {f['movie']}: {f['error']}")
            print("="*50)

def main():
    parser = argparse.ArgumentParser(description="Batch process 8mm movies")
    parser.add_argument("root_dir", help="Root directory containing movie folders")
    parser.add_argument("--config", default="config.json", help="Path to config file")
    parser.add_argument("--no-skip-existing", action="store_true", help="Reprocess existing movies")
    
    args = parser.parse_args()
    
    processor = BatchMovieProcessor(
        root_dir=args.root_dir,
        config_file=args.config,
        skip_existing=not args.no_skip_existing
    )
    
    processor.run()

if __name__ == "__main__":
    main()
