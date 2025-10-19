"""
Document Layout Analysis Module

This module provides functionality for analyzing document layouts using deep learning models.
It can detect and categorize structural elements like titles, paragraphs, tables, and images
within document images.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import layoutparser as lp
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from loguru import logger

from .config import Config


class DocumentLayoutAnalyzer:
    """
    A class for analyzing document layouts using deep learning models.
    
    This class provides methods to load models, process images, detect layout elements,
    and visualize results.
    """
    
    def __init__(self, config: Config) -> None:
        """
        Initialize the DocumentLayoutAnalyzer.
        
        Args:
            config: Configuration object containing model and processing parameters
        """
        self.config = config
        self.model: Optional[lp.Detectron2LayoutModel] = None
        self._setup_logging()
        
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        log_config = self.config.logging
        logger.add(
            log_config.file,
            level=log_config.level,
            format=log_config.format,
            rotation="10 MB",
            retention="7 days"
        )
        
    def load_model(self) -> None:
        """
        Load the pre-trained layout analysis model.
        
        Raises:
            RuntimeError: If model loading fails
        """
        try:
            logger.info("Loading document layout analysis model...")
            model_config = self.config.model
            
            self.model = lp.Detectron2LayoutModel(
                config_path=model_config.config_path,
                label_map=model_config.label_map,
                extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", model_config.confidence_threshold],
            )
            logger.info(f"Model '{model_config.name}' loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Load and preprocess an image for layout analysis.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed RGB image as numpy array
            
        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If image cannot be loaded or processed
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
            
        try:
            # Load image using OpenCV
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
                
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize if necessary
            image_rgb = self._resize_image_if_needed(image_rgb)
            
            logger.info(f"Image loaded successfully: {image_path}")
            return image_rgb
            
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise ValueError(f"Image loading failed: {e}")
    
    def _resize_image_if_needed(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image if it exceeds maximum dimensions.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Resized image if necessary
        """
        height, width = image.shape[:2]
        max_width = self.config.image.max_width
        max_height = self.config.image.max_height
        
        if width > max_width or height > max_height:
            # Calculate scaling factor
            scale_w = max_width / width
            scale_h = max_height / height
            scale = min(scale_w, scale_h)
            
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            logger.info(f"Image resized from {width}x{height} to {new_width}x{new_height}")
            
        return image
    
    def detect_layout(self, image: np.ndarray) -> lp.Layout:
        """
        Detect layout elements in the document image.
        
        Args:
            image: Preprocessed RGB image as numpy array
            
        Returns:
            Layout object containing detected elements
            
        Raises:
            RuntimeError: If model is not loaded or detection fails
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
            
        try:
            logger.info("Performing layout detection...")
            layout = self.model.detect(image)
            logger.info(f"Detected {len(layout)} layout elements")
            return layout
            
        except Exception as e:
            logger.error(f"Layout detection failed: {e}")
            raise RuntimeError(f"Layout detection failed: {e}")
    
    def visualize_layout(
        self, 
        image: np.ndarray, 
        layout: lp.Layout, 
        save_path: Optional[Union[str, Path]] = None
    ) -> np.ndarray:
        """
        Visualize detected layout elements on the image.
        
        Args:
            image: Original RGB image
            layout: Detected layout elements
            save_path: Optional path to save the visualization
            
        Returns:
            Image with drawn layout elements
        """
        try:
            viz_config = self.config.visualization
            
            # Draw bounding boxes
            image_with_boxes = lp.draw_box(
                image, 
                layout, 
                box_width=viz_config.box_width,
                show_element_type=viz_config.show_element_type
            )
            
            # Save if requested
            if save_path and viz_config.save_results:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.imsave(save_path, image_with_boxes)
                logger.info(f"Visualization saved to: {save_path}")
            
            return image_with_boxes
            
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            raise RuntimeError(f"Visualization failed: {e}")
    
    def get_layout_summary(self, layout: lp.Layout) -> Dict[str, List[Dict]]:
        """
        Generate a summary of detected layout elements.
        
        Args:
            layout: Detected layout elements
            
        Returns:
            Dictionary containing categorized layout elements
        """
        summary = {
            "elements": [],
            "count_by_type": {},
            "total_elements": len(layout)
        }
        
        for block in layout:
            element_info = {
                "type": block.type,
                "coordinates": block.coordinates,
                "confidence": getattr(block, 'score', None)
            }
            summary["elements"].append(element_info)
            
            # Count by type
            element_type = block.type
            summary["count_by_type"][element_type] = summary["count_by_type"].get(element_type, 0) + 1
        
        logger.info(f"Layout summary: {summary['total_elements']} elements detected")
        return summary
    
    def analyze_document(self, image_path: Union[str, Path]) -> Dict:
        """
        Complete document analysis pipeline.
        
        Args:
            image_path: Path to the document image
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            # Load image
            image = self.load_image(image_path)
            
            # Detect layout
            layout = self.detect_layout(image)
            
            # Generate summary
            summary = self.get_layout_summary(layout)
            
            # Create visualization
            visualization = self.visualize_layout(image, layout)
            
            results = {
                "image_path": str(image_path),
                "layout": layout,
                "summary": summary,
                "visualization": visualization,
                "success": True
            }
            
            logger.info(f"Document analysis completed successfully for: {image_path}")
            return results
            
        except Exception as e:
            logger.error(f"Document analysis failed for {image_path}: {e}")
            return {
                "image_path": str(image_path),
                "error": str(e),
                "success": False
            }
