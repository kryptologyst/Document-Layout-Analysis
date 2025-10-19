"""
Streamlit Web Interface for Document Layout Analysis

This module provides a user-friendly web interface for the document layout analysis system.
"""

import io
from pathlib import Path
from typing import Optional

import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.config import ConfigManager
from src.document_layout_analyzer import DocumentLayoutAnalyzer
from src.synthetic_data_generator import SyntheticDocumentGenerator


def setup_page_config():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Document Layout Analysis",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def load_config() -> ConfigManager:
    """Load configuration and create necessary directories."""
    config_manager = ConfigManager()
    config = config_manager.load_config()
    config_manager.create_directories()
    return config_manager


def initialize_analyzer(config_manager: ConfigManager) -> DocumentLayoutAnalyzer:
    """Initialize the document layout analyzer."""
    config = config_manager.get_config()
    analyzer = DocumentLayoutAnalyzer(config)
    
    try:
        analyzer.load_model()
        return analyzer
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()


def display_layout_summary(summary: dict):
    """Display layout analysis summary."""
    st.subheader("📊 Layout Analysis Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Elements", summary["total_elements"])
    
    with col2:
        st.metric("Element Types", len(summary["count_by_type"]))
    
    with col3:
        if summary["count_by_type"]:
            most_common = max(summary["count_by_type"], key=summary["count_by_type"].get)
            st.metric("Most Common", f"{most_common} ({summary['count_by_type'][most_common]})")
    
    # Element type breakdown
    if summary["count_by_type"]:
        st.subheader("Element Type Breakdown")
        
        element_data = []
        for element_type, count in summary["count_by_type"].items():
            element_data.append({"Element Type": element_type, "Count": count})
        
        st.dataframe(element_data, use_container_width=True)


def display_element_details(elements: list):
    """Display detailed information about detected elements."""
    st.subheader("🔍 Element Details")
    
    for i, element in enumerate(elements):
        with st.expander(f"Element {i+1}: {element['type']}"):
            st.write(f"**Type:** {element['type']}")
            st.write(f"**Coordinates:** {element['coordinates']}")
            if element.get('confidence'):
                st.write(f"**Confidence:** {element['confidence']:.3f}")


def main():
    """Main Streamlit application."""
    setup_page_config()
    
    st.title("📄 Document Layout Analysis")
    st.markdown("Analyze document layouts using deep learning models to detect titles, paragraphs, tables, and other structural elements.")
    
    # Load configuration
    config_manager = load_config()
    config = config_manager.get_config()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Model settings
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=config.model.confidence_threshold,
        step=0.1,
        help="Minimum confidence score for element detection"
    )
    
    # Update config with user input
    config.model.confidence_threshold = confidence_threshold
    
    # Initialize analyzer
    with st.spinner("Loading model..."):
        analyzer = initialize_analyzer(config_manager)
    
    st.sidebar.success("✅ Model loaded successfully!")
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📤 Upload Document", "🎲 Generate Sample", "ℹ️ About"])
    
    with tab1:
        st.header("Upload Document for Analysis")
        
        uploaded_file = st.file_uploader(
            "Choose a document image",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload a document image to analyze its layout"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Document", use_column_width=True)
            
            # Analyze button
            if st.button("🔍 Analyze Layout", type="primary"):
                with st.spinner("Analyzing document layout..."):
                    try:
                        # Save uploaded file temporarily
                        temp_path = Path("temp_upload.jpg")
                        image.save(temp_path)
                        
                        # Perform analysis
                        results = analyzer.analyze_document(temp_path)
                        
                        if results["success"]:
                            st.success("✅ Analysis completed successfully!")
                            
                            # Display visualization
                            st.subheader("🎨 Layout Visualization")
                            st.image(results["visualization"], caption="Detected Layout Elements", use_column_width=True)
                            
                            # Display summary
                            display_layout_summary(results["summary"])
                            
                            # Display element details
                            display_element_details(results["summary"]["elements"])
                            
                        else:
                            st.error(f"❌ Analysis failed: {results['error']}")
                        
                        # Clean up temp file
                        temp_path.unlink(missing_ok=True)
                        
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {e}")
    
    with tab2:
        st.header("Generate Sample Documents")
        
        st.markdown("Generate synthetic documents for testing the layout analysis system.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            num_samples = st.number_input(
                "Number of samples to generate",
                min_value=1,
                max_value=10,
                value=3,
                help="Number of synthetic documents to generate"
            )
        
        with col2:
            if st.button("🎲 Generate Samples", type="primary"):
                with st.spinner("Generating sample documents..."):
                    try:
                        generator = SyntheticDocumentGenerator()
                        sample_dir = Path(config.paths.sample_images)
                        generated_files = generator.generate_sample_dataset(sample_dir, num_samples)
                        
                        st.success(f"✅ Generated {len(generated_files)} sample documents!")
                        
                        # Display generated samples
                        st.subheader("📁 Generated Samples")
                        
                        for i, file_path in enumerate(generated_files):
                            with st.expander(f"Sample {i+1}: {file_path.name}"):
                                # Load and display image
                                image = Image.open(file_path)
                                st.image(image, caption=file_path.name, use_column_width=True)
                                
                                # Analyze button for each sample
                                if st.button(f"🔍 Analyze Sample {i+1}", key=f"analyze_{i}"):
                                    with st.spinner(f"Analyzing sample {i+1}..."):
                                        try:
                                            results = analyzer.analyze_document(file_path)
                                            
                                            if results["success"]:
                                                st.success("✅ Analysis completed!")
                                                
                                                # Display visualization
                                                st.image(results["visualization"], caption="Layout Analysis", use_column_width=True)
                                                
                                                # Display summary
                                                display_layout_summary(results["summary"])
                                                
                                            else:
                                                st.error(f"❌ Analysis failed: {results['error']}")
                                                
                                        except Exception as e:
                                            st.error(f"❌ Error during analysis: {e}")
                    
                    except Exception as e:
                        st.error(f"❌ Error generating samples: {e}")
    
    with tab3:
        st.header("About Document Layout Analysis")
        
        st.markdown("""
        ## What is Document Layout Analysis?
        
        Document Layout Analysis is a computer vision task that involves detecting and categorizing 
        structural elements within document images. This includes identifying:
        
        - **Text blocks**: Paragraphs and text content
        - **Titles**: Headings and section titles  
        - **Lists**: Bulleted or numbered lists
        - **Tables**: Structured data in tabular format
        - **Figures**: Images, charts, and diagrams
        
        ## How It Works
        
        This system uses deep learning models trained on large datasets of documents to automatically 
        detect and classify layout elements. The model analyzes the visual structure of documents 
        and provides bounding boxes around different elements along with their classifications.
        
        ## Applications
        
        Document layout analysis is essential for:
        
        - **Document digitization**: Converting paper documents to digital formats
        - **Automated data extraction**: Extracting specific information from documents
        - **Document understanding**: Building intelligent document processing systems
        - **Accessibility**: Making documents more accessible to screen readers
        - **Content management**: Organizing and categorizing document collections
        
        ## Technical Details
        
        This implementation uses:
        - **LayoutParser**: A unified toolkit for document layout analysis
        - **Detectron2**: Facebook's computer vision platform
        - **PubLayNet**: Pre-trained model for academic paper layout analysis
        - **Streamlit**: Modern web interface for easy interaction
        """)
        
        st.subheader("🔧 Model Information")
        st.info(f"""
        **Model**: {config.model.name}  
        **Confidence Threshold**: {config.model.confidence_threshold}  
        **Supported Elements**: {', '.join(config.model.label_map.values())}
        """)


if __name__ == "__main__":
    main()
