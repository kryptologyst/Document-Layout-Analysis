# Document Layout Analysis

A Python package for analyzing document layouts using deep learning models. This system can detect and categorize structural elements like titles, paragraphs, tables, lists, and figures within document images.

## Features

- **Deep Learning Models**: Uses state-of-the-art models for document layout analysis
- **Multiple Interfaces**: Web interface (Streamlit), CLI, and Python API
- **Synthetic Data Generation**: Create sample documents for testing
- **Comprehensive Configuration**: YAML-based configuration management
- **Type Safety**: Full type hints and modern Python practices
- **Testing**: Complete test suite with pytest
- **Logging**: Structured logging with loguru
- **Visualization**: Rich visualization of detected layout elements

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for better performance)
- 8GB+ RAM (for model loading)

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Document-Layout-Analysis.git
   cd Document-Layout-Analysis
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install LayoutParser with models:**
   ```bash
   pip install layoutparser[layoutmodels,tesseract]
   ```

## Quick Start

### Web Interface (Recommended)

Launch the Streamlit web interface:

```bash
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8501` and:
1. Upload a document image
2. Click "Analyze Layout" 
3. View the detected elements and visualization

### Command Line Interface

Analyze a single document:

```bash
python cli.py analyze document.jpg
```

Generate sample documents:

```bash
python cli.py generate --count 5
```

Show configuration:

```bash
python cli.py config
```

### Python API

```python
from src.config import ConfigManager
from src.document_layout_analyzer import DocumentLayoutAnalyzer

# Load configuration
config_manager = ConfigManager()
config = config_manager.load_config()
config_manager.create_directories()

# Initialize analyzer
analyzer = DocumentLayoutAnalyzer(config)
analyzer.load_model()

# Analyze document
results = analyzer.analyze_document("document.jpg")

if results["success"]:
    print(f"Detected {results['summary']['total_elements']} elements")
    for element in results['summary']['elements']:
        print(f"{element['type']}: {element['coordinates']}")
```

## 📁 Project Structure

```
document-layout-analysis/
├── src/                          # Source code
│   ├── __init__.py
│   ├── config.py                 # Configuration management
│   ├── document_layout_analyzer.py  # Main analysis class
│   └── synthetic_data_generator.py  # Sample data generation
├── web_app/                      # Streamlit web interface
│   └── app.py
├── tests/                        # Test suite
│   └── test_document_layout.py
├── config/                       # Configuration files
│   └── config.yaml
├── data/                         # Data directory (created automatically)
├── models/                       # Model cache (created automatically)
├── outputs/                      # Output directory (created automatically)
├── logs/                         # Log files (created automatically)
├── cli.py                        # Command line interface
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The system uses YAML configuration files. Key settings in `config/config.yaml`:

```yaml
model:
  name: "PubLayNet"
  config_path: "lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config"
  confidence_threshold: 0.5
  label_map:
    0: "Text"
    1: "Title"
    2: "List"
    3: "Table"
    4: "Figure"

image:
  max_width: 1200
  max_height: 1600
  output_format: "png"

visualization:
  box_width: 3
  figure_size: [12, 8]
  show_element_type: true
  save_results: true
```

## Supported Document Elements

The system can detect and classify the following layout elements:

- **Text**: Paragraphs and text content
- **Title**: Headings and section titles
- **List**: Bulleted or numbered lists
- **Table**: Structured data in tabular format
- **Figure**: Images, charts, and diagrams

## Example Output

```json
{
  "image_path": "document.jpg",
  "summary": {
    "total_elements": 8,
    "count_by_type": {
      "Text": 4,
      "Title": 2,
      "Table": 1,
      "Figure": 1
    },
    "elements": [
      {
        "type": "Title",
        "coordinates": [50, 30, 400, 80],
        "confidence": 0.95
      },
      {
        "type": "Text",
        "coordinates": [50, 100, 400, 200],
        "confidence": 0.87
      }
    ]
  },
  "success": true
}
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Performance Tips

1. **GPU Acceleration**: Ensure CUDA is properly installed for faster inference
2. **Image Size**: Larger images take longer to process. Consider resizing very large documents
3. **Confidence Threshold**: Lower thresholds detect more elements but may include false positives
4. **Batch Processing**: For multiple documents, use the Python API for better efficiency

## 🔧 Advanced Usage

### Custom Model Configuration

You can use different pre-trained models by modifying the configuration:

```yaml
model:
  config_path: "lp://TableBank/faster_rcnn_R_50_FPN_3x/config"  # For table detection
  label_map:
    0: "Table"
```

### Batch Processing

```python
import os
from pathlib import Path

# Process multiple documents
input_dir = Path("input_documents")
output_dir = Path("analysis_results")

for image_file in input_dir.glob("*.jpg"):
    results = analyzer.analyze_document(image_file)
    
    if results["success"]:
        # Save results
        output_file = output_dir / f"{image_file.stem}_analysis.json"
        with open(output_file, 'w') as f:
            json.dump(results['summary'], f, indent=2, default=str)
```

### Custom Visualization

```python
import matplotlib.pyplot as plt

# Custom visualization
fig, ax = plt.subplots(figsize=(12, 8))
ax.imshow(results['visualization'])
ax.set_title("Document Layout Analysis")
ax.axis('off')

# Add custom annotations
for element in results['summary']['elements']:
    coords = element['coordinates']
    ax.annotate(
        element['type'],
        (coords[0], coords[1]),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7)
    )

plt.tight_layout()
plt.savefig("custom_analysis.png", dpi=300, bbox_inches='tight')
```

## Troubleshooting

### Common Issues

1. **Model Loading Fails**
   - Ensure internet connection for downloading models
   - Check available disk space (models can be large)
   - Verify CUDA installation if using GPU

2. **Memory Issues**
   - Reduce image size in configuration
   - Use CPU instead of GPU if memory is limited
   - Process images one at a time

3. **Import Errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility (3.8+)

### Getting Help

- Check the logs in the `logs/` directory for detailed error messages
- Run `python cli.py config` to verify configuration
- Use the test suite to verify installation: `pytest tests/`

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest tests/`
6. Commit your changes: `git commit -m "Add feature"`
7. Push to the branch: `git push origin feature-name`
8. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [LayoutParser](https://github.com/Layout-Parser/layout-parser) - The core layout analysis library
- [Detectron2](https://github.com/facebookresearch/detectron2) - Computer vision platform
- [PubLayNet](https://github.com/ibm-aur-nlp/PubLayNet) - Pre-trained model dataset
- [Streamlit](https://streamlit.io/) - Web interface framework

## References

- [LayoutParser Paper](https://arxiv.org/abs/2003.03608)
- [PubLayNet Dataset](https://arxiv.org/abs/1908.07836)
- [Detectron2 Paper](https://arxiv.org/abs/1903.10625)
# Document-Layout-Analysis
