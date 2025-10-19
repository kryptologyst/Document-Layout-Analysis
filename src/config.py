"""
Configuration management module for Document Layout Analysis.

This module handles loading and managing configuration settings from YAML files.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from loguru import logger


@dataclass
class ModelConfig:
    """Configuration for the layout analysis model."""
    name: str
    config_path: str
    confidence_threshold: float
    label_map: Dict[int, str]


@dataclass
class ImageConfig:
    """Configuration for image processing."""
    max_width: int
    max_height: int
    output_format: str


@dataclass
class VisualizationConfig:
    """Configuration for visualization settings."""
    box_width: int
    figure_size: List[int]
    show_element_type: bool
    save_results: bool


@dataclass
class PathsConfig:
    """Configuration for file paths."""
    data_dir: str
    models_dir: str
    output_dir: str
    sample_images: str


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""
    level: str
    format: str
    file: str


@dataclass
class Config:
    """Main configuration class containing all settings."""
    model: ModelConfig
    image: ImageConfig
    visualization: VisualizationConfig
    paths: PathsConfig
    logging: LoggingConfig


class ConfigManager:
    """Manages loading and accessing configuration settings."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file. If None, uses default path.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        
        self.config_path = config_path
        self._config: Optional[Config] = None
    
    def load_config(self) -> Config:
        """
        Load configuration from YAML file.
        
        Returns:
            Loaded configuration object
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If config file is invalid YAML
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r') as file:
                config_data = yaml.safe_load(file)
            
            # Create configuration objects
            config = Config(
                model=ModelConfig(**config_data['model']),
                image=ImageConfig(**config_data['image']),
                visualization=VisualizationConfig(**config_data['visualization']),
                paths=PathsConfig(**config_data['paths']),
                logging=LoggingConfig(**config_data['logging'])
            )
            
            self._config = config
            logger.info(f"Configuration loaded from: {self.config_path}")
            return config
            
        except yaml.YAMLError as e:
            logger.error(f"Invalid YAML in config file: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
    
    def get_config(self) -> Config:
        """
        Get the current configuration.
        
        Returns:
            Current configuration object
            
        Raises:
            RuntimeError: If configuration hasn't been loaded
        """
        if self._config is None:
            raise RuntimeError("Configuration not loaded. Call load_config() first.")
        return self._config
    
    def create_directories(self) -> None:
        """Create necessary directories based on configuration."""
        if self._config is None:
            raise RuntimeError("Configuration not loaded. Call load_config() first.")
        
        paths = self._config.paths
        directories = [
            paths.data_dir,
            paths.models_dir,
            paths.output_dir,
            paths.sample_images,
            Path(paths.logging.file).parent
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.debug(f"Created directory: {directory}")
