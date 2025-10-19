#!/usr/bin/env python3
"""
Main entry point for Document Layout Analysis

This script demonstrates the basic usage of the document layout analysis system.
It can be used as a simple example or starting point for custom implementations.
"""

import sys
from pathlib import Path

from src.config import ConfigManager
from src.document_layout_analyzer import DocumentLayoutAnalyzer
from src.synthetic_data_generator import SyntheticDocumentGenerator


def main():
    """Main function demonstrating document layout analysis."""
    print("📄 Document Layout Analysis Demo")
    print("=" * 40)
    
    try:
        # Load configuration
        print("Loading configuration...")
        config_manager = ConfigManager()
        config = config_manager.load_config()
        config_manager.create_directories()
        print("✅ Configuration loaded successfully!")
        
        # Initialize analyzer
        print("Initializing document layout analyzer...")
        analyzer = DocumentLayoutAnalyzer(config)
        analyzer.load_model()
        print("✅ Model loaded successfully!")
        
        # Check if sample image exists
        sample_image_path = Path("invoice_sample.jpg")
        
        if not sample_image_path.exists():
            print("📝 Sample image not found. Generating synthetic document...")
            
            # Generate a sample document
            generator = SyntheticDocumentGenerator()
            sample_image = generator.create_invoice_document()
            
            # Save the sample image
            import cv2
            sample_bgr = cv2.cvtColor(sample_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sample_image_path), sample_bgr)
            print(f"✅ Sample document created: {sample_image_path}")
        
        # Analyze the document
        print(f"🔍 Analyzing document: {sample_image_path}")
        results = analyzer.analyze_document(sample_image_path)
        
        if results["success"]:
            print("✅ Analysis completed successfully!")
            
            # Display results
            summary = results["summary"]
            print(f"\n📊 Analysis Results:")
            print(f"Total elements detected: {summary['total_elements']}")
            
            print(f"\nElement breakdown:")
            for element_type, count in summary["count_by_type"].items():
                print(f"  {element_type}: {count}")
            
            print(f"\nDetailed elements:")
            for i, element in enumerate(summary["elements"]):
                print(f"  {i+1}. {element['type']}: {element['coordinates']}")
                if element.get('confidence'):
                    print(f"     Confidence: {element['confidence']:.3f}")
            
            # Save visualization
            output_path = Path("layout_analysis_result.png")
            import matplotlib.pyplot as plt
            plt.imsave(output_path, results["visualization"])
            print(f"\n🎨 Visualization saved to: {output_path}")
            
        else:
            print(f"❌ Analysis failed: {results['error']}")
            return 1
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    print("\n🎉 Demo completed successfully!")
    print("\nFor more advanced usage:")
    print("  - Web interface: streamlit run web_app/app.py")
    print("  - CLI: python cli.py --help")
    print("  - API: See README.md for examples")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
