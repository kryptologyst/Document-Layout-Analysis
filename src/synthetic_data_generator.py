"""
Synthetic Dataset Generator for Document Layout Analysis

This module creates synthetic document images with known layout elements
for testing and demonstration purposes.
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from loguru import logger


class SyntheticDocumentGenerator:
    """
    Generates synthetic document images with various layout elements.
    
    This class creates realistic-looking documents with titles, paragraphs,
    tables, lists, and figures for testing the layout analysis system.
    """
    
    def __init__(self, width: int = 800, height: int = 1000):
        """
        Initialize the synthetic document generator.
        
        Args:
            width: Width of generated documents
            height: Height of generated documents
        """
        self.width = width
        self.height = height
        self.background_color = (255, 255, 255)  # White background
        
    def create_invoice_document(self) -> np.ndarray:
        """
        Create a synthetic invoice document.
        
        Returns:
            Synthetic invoice image as numpy array
        """
        # Create white background
        img = Image.new('RGB', (self.width, self.height), self.background_color)
        draw = ImageDraw.Draw(img)
        
        # Try to use a default font, fallback to basic if not available
        try:
            font_large = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
            font_medium = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 16)
            font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        y_position = 50
        
        # Title
        draw.text((50, y_position), "INVOICE", fill=(0, 0, 0), font=font_large)
        y_position += 60
        
        # Company info
        draw.text((50, y_position), "From: ABC Company", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        draw.text((50, y_position), "123 Business St", fill=(0, 0, 0), font=font_small)
        y_position += 20
        draw.text((50, y_position), "City, State 12345", fill=(0, 0, 0), font=font_small)
        y_position += 40
        
        # Invoice details
        draw.text((400, y_position), "Invoice #: INV-001", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        draw.text((400, y_position), "Date: 2024-01-15", fill=(0, 0, 0), font=font_medium)
        y_position += 50
        
        # Table header
        table_y = y_position
        draw.rectangle([50, table_y, 750, table_y + 30], outline=(0, 0, 0))
        draw.text((60, table_y + 8), "Description", fill=(0, 0, 0), font=font_medium)
        draw.text((300, table_y + 8), "Quantity", fill=(0, 0, 0), font=font_medium)
        draw.text((450, table_y + 8), "Price", fill=(0, 0, 0), font=font_medium)
        draw.text((600, table_y + 8), "Total", fill=(0, 0, 0), font=font_medium)
        
        # Table rows
        items = [
            ("Consulting Services", "10", "$100.00", "$1,000.00"),
            ("Software License", "1", "$500.00", "$500.00"),
            ("Support", "5", "$50.00", "$250.00")
        ]
        
        for i, (desc, qty, price, total) in enumerate(items):
            row_y = table_y + 30 + (i * 25)
            draw.rectangle([50, row_y, 750, row_y + 25], outline=(0, 0, 0))
            draw.text((60, row_y + 5), desc, fill=(0, 0, 0), font=font_small)
            draw.text((300, row_y + 5), qty, fill=(0, 0, 0), font=font_small)
            draw.text((450, row_y + 5), price, fill=(0, 0, 0), font=font_small)
            draw.text((600, row_y + 5), total, fill=(0, 0, 0), font=font_small)
        
        # Total
        total_y = table_y + 30 + (len(items) * 25) + 20
        draw.text((600, total_y), "Total: $1,750.00", fill=(0, 0, 0), font=font_medium)
        
        # Convert to numpy array
        return np.array(img)
    
    def create_resume_document(self) -> np.ndarray:
        """
        Create a synthetic resume document.
        
        Returns:
            Synthetic resume image as numpy array
        """
        img = Image.new('RGB', (self.width, self.height), self.background_color)
        draw = ImageDraw.Draw(img)
        
        try:
            font_large = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 20)
            font_medium = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 14)
            font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        y_position = 50
        
        # Name (Title)
        draw.text((50, y_position), "John Doe", fill=(0, 0, 0), font=font_large)
        y_position += 40
        
        # Contact info
        draw.text((50, y_position), "Email: john.doe@email.com", fill=(0, 0, 0), font=font_small)
        y_position += 20
        draw.text((50, y_position), "Phone: (555) 123-4567", fill=(0, 0, 0), font=font_small)
        y_position += 40
        
        # Experience section
        draw.text((50, y_position), "EXPERIENCE", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        
        # Experience items (as a list)
        experiences = [
            "Software Engineer at Tech Corp (2020-2024)",
            "Junior Developer at StartupXYZ (2018-2020)",
            "Intern at BigCompany (2017-2018)"
        ]
        
        for exp in experiences:
            draw.text((70, y_position), f"• {exp}", fill=(0, 0, 0), font=font_small)
            y_position += 20
        
        y_position += 20
        
        # Education section
        draw.text((50, y_position), "EDUCATION", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        draw.text((70, y_position), "• Bachelor of Computer Science, University ABC (2014-2018)", fill=(0, 0, 0), font=font_small)
        
        # Convert to numpy array
        return np.array(img)
    
    def create_academic_paper(self) -> np.ndarray:
        """
        Create a synthetic academic paper document.
        
        Returns:
            Synthetic academic paper image as numpy array
        """
        img = Image.new('RGB', (self.width, self.height), self.background_color)
        draw = ImageDraw.Draw(img)
        
        try:
            font_large = ImageFont.truetype("/System/Library/Fonts/Times.ttc", 18)
            font_medium = ImageFont.truetype("/System/Library/Fonts/Times.ttc", 14)
            font_small = ImageFont.truetype("/System/Library/Fonts/Times.ttc", 12)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        y_position = 50
        
        # Title
        draw.text((50, y_position), "Deep Learning Approaches to Document Layout Analysis", fill=(0, 0, 0), font=font_large)
        y_position += 50
        
        # Authors
        draw.text((50, y_position), "Author Name, Co-Author Name", fill=(0, 0, 0), font=font_medium)
        y_position += 40
        
        # Abstract
        draw.text((50, y_position), "Abstract", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        
        abstract_text = ("This paper presents a comprehensive study of deep learning methods "
                        "for document layout analysis. We evaluate various neural network "
                        "architectures and propose novel approaches for detecting and "
                        "classifying document elements.")
        
        # Simple text wrapping
        words = abstract_text.split()
        line = ""
        for word in words:
            test_line = line + word + " "
            if len(test_line) > 60:  # Approximate character limit
                draw.text((50, y_position), line.strip(), fill=(0, 0, 0), font=font_small)
                y_position += 20
                line = word + " "
            else:
                line = test_line
        
        if line.strip():
            draw.text((50, y_position), line.strip(), fill=(0, 0, 0), font=font_small)
            y_position += 40
        
        # Introduction
        draw.text((50, y_position), "1. Introduction", fill=(0, 0, 0), font=font_medium)
        y_position += 30
        
        intro_text = ("Document layout analysis is a crucial task in document understanding "
                     "systems. Traditional methods rely on hand-crafted features, but recent "
                     "advances in deep learning have shown promising results.")
        
        words = intro_text.split()
        line = ""
        for word in words:
            test_line = line + word + " "
            if len(test_line) > 60:
                draw.text((50, y_position), line.strip(), fill=(0, 0, 0), font=font_small)
                y_position += 20
                line = word + " "
            else:
                line = test_line
        
        if line.strip():
            draw.text((50, y_position), line.strip(), fill=(0, 0, 0), font=font_small)
        
        # Convert to numpy array
        return np.array(img)
    
    def generate_sample_dataset(self, output_dir: Path, num_samples: int = 5) -> List[Path]:
        """
        Generate a sample dataset of synthetic documents.
        
        Args:
            output_dir: Directory to save generated images
            num_samples: Number of samples to generate
            
        Returns:
            List of paths to generated images
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        generated_files = []
        
        # Generate different types of documents
        document_types = [
            ("invoice", self.create_invoice_document),
            ("resume", self.create_resume_document),
            ("academic", self.create_academic_paper)
        ]
        
        for i in range(num_samples):
            doc_type, generator_func = document_types[i % len(document_types)]
            filename = f"{doc_type}_sample_{i+1}.jpg"
            filepath = output_dir / filename
            
            # Generate document
            document_img = generator_func()
            
            # Convert to OpenCV format and save
            document_bgr = cv2.cvtColor(document_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(filepath), document_bgr)
            
            generated_files.append(filepath)
            logger.info(f"Generated sample document: {filepath}")
        
        return generated_files
