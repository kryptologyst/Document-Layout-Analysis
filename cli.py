#!/usr/bin/env python3
"""
Command Line Interface for Document Layout Analysis

This module provides a command-line interface for analyzing document layouts.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from src.config import ConfigManager
from src.document_layout_analyzer import DocumentLayoutAnalyzer
from src.synthetic_data_generator import SyntheticDocumentGenerator


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Document Layout Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a single document
  python cli.py analyze document.jpg
  
  # Analyze with custom confidence threshold
  python cli.py analyze document.jpg --confidence 0.7
  
  # Generate sample documents
  python cli.py generate --count 5
  
  # Analyze and save results
  python cli.py analyze document.jpg --output results.json --save-viz
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze document layout')
    analyze_parser.add_argument('image_path', help='Path to document image')
    analyze_parser.add_argument('--confidence', type=float, default=0.5,
                              help='Confidence threshold (default: 0.5)')
    analyze_parser.add_argument('--output', help='Output file for results (JSON format)')
    analyze_parser.add_argument('--save-viz', action='store_true',
                              help='Save visualization image')
    analyze_parser.add_argument('--viz-path', help='Path for saved visualization')
    
    # Generate command
    generate_parser = subparsers.add_parser('generate', help='Generate sample documents')
    generate_parser.add_argument('--count', type=int, default=3,
                               help='Number of samples to generate (default: 3)')
    generate_parser.add_argument('--output-dir', help='Output directory for samples')
    
    # Config command
    config_parser = subparsers.add_parser('config', help='Show configuration')
    config_parser.add_argument('--config-path', help='Path to configuration file')
    
    return parser


def analyze_document(args) -> int:
    """Analyze a document and display results."""
    try:
        # Load configuration
        config_manager = ConfigManager()
        config = config_manager.load_config()
        config_manager.create_directories()
        
        # Update confidence threshold if specified
        config.model.confidence_threshold = args.confidence
        
        # Initialize analyzer
        print("Loading model...")
        analyzer = DocumentLayoutAnalyzer(config)
        analyzer.load_model()
        print("✅ Model loaded successfully!")
        
        # Analyze document
        print(f"Analyzing document: {args.image_path}")
        results = analyzer.analyze_document(args.image_path)
        
        if not results["success"]:
            print(f"❌ Analysis failed: {results['error']}")
            return 1
        
        # Display results
        print("\n📊 Analysis Results:")
        print(f"Total elements detected: {results['summary']['total_elements']}")
        
        print("\nElement breakdown:")
        for element_type, count in results['summary']['count_by_type'].items():
            print(f"  {element_type}: {count}")
        
        print("\nDetailed elements:")
        for i, element in enumerate(results['summary']['elements']):
            print(f"  {i+1}. {element['type']}: {element['coordinates']}")
            if element.get('confidence'):
                print(f"     Confidence: {element['confidence']:.3f}")
        
        # Save results to file if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare results for JSON serialization
            json_results = {
                "image_path": results["image_path"],
                "summary": results["summary"],
                "success": results["success"]
            }
            
            with open(output_path, 'w') as f:
                json.dump(json_results, f, indent=2, default=str)
            
            print(f"\n💾 Results saved to: {output_path}")
        
        # Save visualization if requested
        if args.save_viz:
            viz_path = args.viz_path or "layout_analysis_result.png"
            viz_path = Path(viz_path)
            viz_path.parent.mkdir(parents=True, exist_ok=True)
            
            import matplotlib.pyplot as plt
            plt.imsave(viz_path, results["visualization"])
            print(f"🎨 Visualization saved to: {viz_path}")
        
        print("\n✅ Analysis completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


def generate_samples(args) -> int:
    """Generate sample documents."""
    try:
        # Load configuration
        config_manager = ConfigManager()
        config = config_manager.load_config()
        config_manager.create_directories()
        
        # Determine output directory
        output_dir = Path(args.output_dir) if args.output_dir else Path(config.paths.sample_images)
        
        print(f"Generating {args.count} sample documents...")
        
        # Generate samples
        generator = SyntheticDocumentGenerator()
        generated_files = generator.generate_sample_dataset(output_dir, args.count)
        
        print(f"✅ Generated {len(generated_files)} sample documents:")
        for file_path in generated_files:
            print(f"  📄 {file_path}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


def show_config(args) -> int:
    """Show current configuration."""
    try:
        config_path = Path(args.config_path) if args.config_path else None
        config_manager = ConfigManager(config_path)
        config = config_manager.load_config()
        
        print("📋 Current Configuration:")
        print(f"Model: {config.model.name}")
        print(f"Config Path: {config.model.config_path}")
        print(f"Confidence Threshold: {config.model.confidence_threshold}")
        print(f"Label Map: {config.model.label_map}")
        print(f"Max Image Size: {config.image.max_width}x{config.image.max_height}")
        print(f"Data Directory: {config.paths.data_dir}")
        print(f"Output Directory: {config.paths.output_dir}")
        print(f"Logging Level: {config.logging.level}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return 1


def main() -> int:
    """Main CLI function."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    if args.command == 'analyze':
        return analyze_document(args)
    elif args.command == 'generate':
        return generate_samples(args)
    elif args.command == 'config':
        return show_config(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
