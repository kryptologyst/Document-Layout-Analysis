"""
Test suite for Document Layout Analysis

This module contains unit tests for the document layout analysis system.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.config import ConfigManager, Config, ModelConfig, ImageConfig, VisualizationConfig, PathsConfig, LoggingConfig
from src.document_layout_analyzer import DocumentLayoutAnalyzer
from src.synthetic_data_generator import SyntheticDocumentGenerator


class TestConfigManager:
    """Test cases for ConfigManager."""
    
    def test_config_loading(self):
        """Test configuration loading from YAML file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: "TestModel"
  config_path: "test_config"
  confidence_threshold: 0.7
  label_map:
    0: "Text"
    1: "Title"

image:
  max_width: 1000
  max_height: 1200
  output_format: "jpg"

visualization:
  box_width: 2
  figure_size: [10, 8]
  show_element_type: false
  save_results: true

paths:
  data_dir: "test_data"
  models_dir: "test_models"
  output_dir: "test_output"
  sample_images: "test_samples"

logging:
  level: "DEBUG"
  format: "test_format"
  file: "test.log"
            """)
            f.flush()
            
            config_manager = ConfigManager(Path(f.name))
            config = config_manager.load_config()
            
            assert config.model.name == "TestModel"
            assert config.model.confidence_threshold == 0.7
            assert config.image.max_width == 1000
            assert config.logging.level == "DEBUG"
            
            # Clean up
            Path(f.name).unlink()
    
    def test_config_not_found(self):
        """Test error handling when config file doesn't exist."""
        config_manager = ConfigManager(Path("nonexistent.yaml"))
        
        with pytest.raises(FileNotFoundError):
            config_manager.load_config()
    
    def test_create_directories(self):
        """Test directory creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text("""
model:
  name: "Test"
  config_path: "test"
  confidence_threshold: 0.5
  label_map: {0: "Text"}

image:
  max_width: 800
  max_height: 1000
  output_format: "png"

visualization:
  box_width: 3
  figure_size: [12, 8]
  show_element_type: true
  save_results: true

paths:
  data_dir: "data"
  models_dir: "models"
  output_dir: "output"
  sample_images: "samples"

logging:
  level: "INFO"
  format: "test"
  file: "logs/test.log"
            """)
            
            config_manager = ConfigManager(config_path)
            config = config_manager.load_config()
            config_manager.create_directories()
            
            # Check that directories were created
            assert Path(temp_dir, "data").exists()
            assert Path(temp_dir, "models").exists()
            assert Path(temp_dir, "output").exists()
            assert Path(temp_dir, "samples").exists()
            assert Path(temp_dir, "logs").exists()


class TestSyntheticDocumentGenerator:
    """Test cases for SyntheticDocumentGenerator."""
    
    def test_generator_initialization(self):
        """Test generator initialization."""
        generator = SyntheticDocumentGenerator(width=400, height=600)
        assert generator.width == 400
        assert generator.height == 600
        assert generator.background_color == (255, 255, 255)
    
    def test_invoice_document_creation(self):
        """Test invoice document creation."""
        generator = SyntheticDocumentGenerator()
        invoice_img = generator.create_invoice_document()
        
        assert invoice_img.shape[0] == generator.height
        assert invoice_img.shape[1] == generator.width
        assert invoice_img.shape[2] == 3  # RGB channels
    
    def test_resume_document_creation(self):
        """Test resume document creation."""
        generator = SyntheticDocumentGenerator()
        resume_img = generator.create_resume_document()
        
        assert resume_img.shape[0] == generator.height
        assert resume_img.shape[1] == generator.width
        assert resume_img.shape[2] == 3  # RGB channels
    
    def test_academic_paper_creation(self):
        """Test academic paper creation."""
        generator = SyntheticDocumentGenerator()
        paper_img = generator.create_academic_paper()
        
        assert paper_img.shape[0] == generator.height
        assert paper_img.shape[1] == generator.width
        assert paper_img.shape[2] == 3  # RGB channels
    
    def test_sample_dataset_generation(self):
        """Test sample dataset generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            generator = SyntheticDocumentGenerator()
            output_dir = Path(temp_dir)
            
            generated_files = generator.generate_sample_dataset(output_dir, num_samples=3)
            
            assert len(generated_files) == 3
            for file_path in generated_files:
                assert file_path.exists()
                assert file_path.suffix == '.jpg'


class TestDocumentLayoutAnalyzer:
    """Test cases for DocumentLayoutAnalyzer."""
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization."""
        config = Config(
            model=ModelConfig("Test", "test", 0.5, {0: "Text"}),
            image=ImageConfig(800, 1000, "png"),
            visualization=VisualizationConfig(3, [12, 8], True, True),
            paths=PathsConfig("data", "models", "output", "samples"),
            logging=LoggingConfig("INFO", "test", "test.log")
        )
        
        analyzer = DocumentLayoutAnalyzer(config)
        assert analyzer.config == config
        assert analyzer.model is None
    
    @patch('src.document_layout_analyzer.lp.Detectron2LayoutModel')
    def test_model_loading(self, mock_model_class):
        """Test model loading."""
        config = Config(
            model=ModelConfig("Test", "test", 0.5, {0: "Text"}),
            image=ImageConfig(800, 1000, "png"),
            visualization=VisualizationConfig(3, [12, 8], True, True),
            paths=PathsConfig("data", "models", "output", "samples"),
            logging=LoggingConfig("INFO", "test", "test.log")
        )
        
        mock_model = Mock()
        mock_model_class.return_value = mock_model
        
        analyzer = DocumentLayoutAnalyzer(config)
        analyzer.load_model()
        
        assert analyzer.model == mock_model
        mock_model_class.assert_called_once()
    
    def test_image_resizing(self):
        """Test image resizing functionality."""
        config = Config(
            model=ModelConfig("Test", "test", 0.5, {0: "Text"}),
            image=ImageConfig(400, 500, "png"),  # Small max dimensions
            visualization=VisualizationConfig(3, [12, 8], True, True),
            paths=PathsConfig("data", "models", "output", "samples"),
            logging=LoggingConfig("INFO", "test", "test.log")
        )
        
        analyzer = DocumentLayoutAnalyzer(config)
        
        # Create a large test image
        large_image = np.ones((1000, 1200, 3), dtype=np.uint8) * 255
        
        resized_image = analyzer._resize_image_if_needed(large_image)
        
        assert resized_image.shape[0] <= 500
        assert resized_image.shape[1] <= 400
    
    def test_layout_summary_generation(self):
        """Test layout summary generation."""
        config = Config(
            model=ModelConfig("Test", "test", 0.5, {0: "Text"}),
            image=ImageConfig(800, 1000, "png"),
            visualization=VisualizationConfig(3, [12, 8], True, True),
            paths=PathsConfig("data", "models", "output", "samples"),
            logging=LoggingConfig("INFO", "test", "test.log")
        )
        
        analyzer = DocumentLayoutAnalyzer(config)
        
        # Mock layout object
        mock_layout = Mock()
        mock_block1 = Mock()
        mock_block1.type = "Text"
        mock_block1.coordinates = [10, 20, 100, 200]
        mock_block1.score = 0.9
        
        mock_block2 = Mock()
        mock_block2.type = "Title"
        mock_block2.coordinates = [10, 5, 200, 25]
        mock_block2.score = 0.8
        
        mock_layout.__iter__ = Mock(return_value=iter([mock_block1, mock_block2]))
        mock_layout.__len__ = Mock(return_value=2)
        
        summary = analyzer.get_layout_summary(mock_layout)
        
        assert summary["total_elements"] == 2
        assert summary["count_by_type"]["Text"] == 1
        assert summary["count_by_type"]["Title"] == 1
        assert len(summary["elements"]) == 2


if __name__ == "__main__":
    pytest.main([__file__])
