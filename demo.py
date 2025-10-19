#!/usr/bin/env python3
"""
Demo script for Document Layout Analysis

This script demonstrates the system by generating sample documents and analyzing them.
"""

import sys
from pathlib import Path

from src.config import ConfigManager
from src.document_layout_analyzer import DocumentLayoutAnalyzer
from src.synthetic_data_generator import SyntheticDocumentGenerator


def run_demo():
    """Run a complete demo of the document layout analysis system."""
    print("🚀 Document Layout Analysis Demo")
    print("=" * 50)
    
    try:
        # Step 1: Setup
        print("1️⃣ Setting up configuration...")
        config_manager = ConfigManager()
        config = config_manager.load_config()
        config_manager.create_directories()
        print("   ✅ Configuration loaded")
        
        # Step 2: Generate sample documents
        print("\n2️⃣ Generating sample documents...")
        generator = SyntheticDocumentGenerator()
        sample_dir = Path("demo_samples")
        sample_dir.mkdir(exist_ok=True)
        
        generated_files = generator.generate_sample_dataset(sample_dir, num_samples=3)
        print(f"   ✅ Generated {len(generated_files)} sample documents")
        
        # Step 3: Initialize analyzer
        print("\n3️⃣ Loading analysis model...")
        analyzer = DocumentLayoutAnalyzer(config)
        analyzer.load_model()
        print("   ✅ Model loaded successfully")
        
        # Step 4: Analyze each sample
        print("\n4️⃣ Analyzing documents...")
        results = []
        
        for i, file_path in enumerate(generated_files):
            print(f"   📄 Analyzing {file_path.name}...")
            
            analysis_result = analyzer.analyze_document(file_path)
            results.append(analysis_result)
            
            if analysis_result["success"]:
                summary = analysis_result["summary"]
                print(f"      ✅ Detected {summary['total_elements']} elements")
                
                # Show element breakdown
                for element_type, count in summary["count_by_type"].items():
                    print(f"         {element_type}: {count}")
            else:
                print(f"      ❌ Analysis failed: {analysis_result['error']}")
        
        # Step 5: Summary
        print("\n5️⃣ Demo Summary:")
        successful_analyses = sum(1 for r in results if r["success"])
        print(f"   📊 Successfully analyzed {successful_analyses}/{len(results)} documents")
        
        total_elements = sum(r["summary"]["total_elements"] for r in results if r["success"])
        print(f"   🔍 Total elements detected: {total_elements}")
        
        # Step 6: Next steps
        print("\n🎯 Next Steps:")
        print("   • Web Interface: streamlit run web_app/app.py")
        print("   • CLI Usage: python cli.py --help")
        print("   • Custom Analysis: See README.md for API examples")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("   • Ensure all dependencies are installed: pip install -r requirements.txt")
        print("   • Check internet connection for model download")
        print("   • Verify Python version (3.8+ required)")
        return False


if __name__ == "__main__":
    success = run_demo()
    sys.exit(0 if success else 1)
