"""
Utilities Package - Document Processing and Visualization
=========================================================

This package contains utilities for document preprocessing, OCR,
and visualization of model outputs.

Components:
-----------
1. DocumentPreprocessor: PDF/image preprocessing and enhancement
2. DocumentOCR: Text extraction using PaddleOCR
3. AttentionVisualizer: Attention heatmaps and explainability charts

Usage Example:
--------------
    from utils import (
        DocumentPreprocessor,
        DocumentOCR,
        AttentionVisualizer,
        create_preprocessor_from_config,
        create_ocr_from_config,
        create_visualizer_from_config
    )
    
    # Initialize components
    preprocessor = DocumentPreprocessor(dpi=300, enhance=False)
    ocr = DocumentOCR(lang='en', use_gpu=True)
    visualizer = AttentionVisualizer(alpha=0.4)
    
    # Process document
    images = preprocessor.process_pdf('document.pdf')
    words_list, boxes_list = [], []
    for img in images:
        words, boxes = ocr.extract_text_and_boxes(img)
        words_list.append(words)
        boxes_list.append(boxes)
"""

from .preprocessing import (
    DocumentPreprocessor,
    create_preprocessor_from_config
)

from .ocr import (
    DocumentOCR,
    create_ocr_from_config
)

from .visualization import (
    AttentionVisualizer,
    create_visualizer_from_config
)


# Package metadata
__version__ = "2.0.0"
__author__ = "Insurance Document Classification Team"


# Public API
__all__ = [
    # Main components
    'DocumentPreprocessor',
    'DocumentOCR',
    'AttentionVisualizer',
    
    # Factory functions
    'create_preprocessor_from_config',
    'create_ocr_from_config',
    'create_visualizer_from_config',
    
    # Metadata
    '__version__',
]


def get_utils_info():
    """Get information about available utilities"""
    return {
        'version': __version__,
        'components': {
            'preprocessor': 'DocumentPreprocessor',
            'ocr': 'DocumentOCR (PaddleOCR)',
            'visualizer': 'AttentionVisualizer'
        },
        'features': {
            'preprocessing': [
                'PDF to image conversion',
                'Image enhancement (optional)',
                'Aspect ratio preservation',
                'Box normalization',
                'Batch processing'
            ],
            'ocr': [
                'Multi-language support',
                'Confidence filtering',
                'Text merging',
                'Batch extraction',
                'Error recovery'
            ],
            'visualization': [
                'Attention heatmaps',
                'Token highlighting',
                'Page importance charts',
                'Multi-page summaries',
                'Fallback rendering'
            ]
        }
    }


def print_utils_summary():
    """Print summary of available utilities"""
    print("=" * 70)
    print("UTILITIES PACKAGE - COMPONENTS")
    print("=" * 70)
    print("\n📦 AVAILABLE UTILITIES\n")
    
    info = get_utils_info()
    
    for component, features in info['features'].items():
        print(f"  {component.upper()}:")
        for feature in features:
            print(f"    - {feature}")
        print()
    
    print("=" * 70)
    print(f"Version: {__version__}")
    print("=" * 70 + "\n")


# Convenience function for quick initialization of all utilities
def quick_init_all(config_path: str = "config.yaml", use_gpu: bool = False):
    """
    Initialize all utilities from config
    
    Args:
        config_path: Path to configuration file
        use_gpu: Whether to use GPU for OCR
    
    Returns:
        Tuple of (preprocessor, ocr, visualizer)
    """
    import yaml
    from pathlib import Path
    
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    preprocessor = create_preprocessor_from_config(config)
    
    # Override GPU setting
    config_ocr = config.get('ocr', {}).copy()
    config_ocr['use_gpu'] = use_gpu
    ocr = DocumentOCR(**config_ocr)
    
    visualizer = create_visualizer_from_config(config)
    
    return preprocessor, ocr, visualizer


if __name__ == "__main__":
    print_utils_summary()
    info = get_utils_info()
    print("\n📚 Utilities Information:")
    print(f"  Version: {info['version']}")
    print(f"  Components: {list(info['components'].values())}")
