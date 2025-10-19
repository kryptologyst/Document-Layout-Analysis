"""
Document Layout Analysis Package

A modern Python package for analyzing document layouts using deep learning models.
"""

from .config import Config, ConfigManager
from .document_layout_analyzer import DocumentLayoutAnalyzer

__version__ = "1.0.0"
__author__ = "AI Projects Team"

__all__ = [
    "Config",
    "ConfigManager", 
    "DocumentLayoutAnalyzer"
]
