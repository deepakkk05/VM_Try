"""
Models Package - Insurance Document Classification
=====================================================

This package contains the multi-modal transformer architecture for
document classification with hierarchical explainability.

Architecture Overview:
----------------------
1. LayoutLMv3PageEncoder: Extracts multi-modal features from individual pages
2. MultiPageAggregator: Aggregates page-level features into document representation
3. DocumentClassifier: End-to-end classification pipeline with explainability

Key Improvements in v2.0:
-------------------------
- Custom transformer aggregator (replaced pretrained MiniLM)
- No dimensionality reduction (maintains 768-dim throughout)
- Proper training/inference mode handling
- Comprehensive error handling
- Support for model checkpointing

Usage Example:
--------------
    from models import DocumentClassifier, create_classifier_from_config
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create classifier
    classifier = create_classifier_from_config(config, device='cuda')
    
    # Load trained weights (CRITICAL!)
    classifier.load_checkpoint('checkpoints/best_model.pth')
    
    # Run inference
    result = classifier.predict(images, words_list, boxes_list)
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")

Components:
-----------
"""

from .layoutlmv3_encoder import (
    LayoutLMv3PageEncoder,
    create_encoder_from_config
)

from .multipage_aggregator import (
    MultiPageAggregator,
    MultiHeadAttentionPooling,
    AttentionPooling,
    create_aggregator_from_config
)

from .document_classifier import (
    DocumentClassifier,
    ImprovedMultiPageAggregator,
    create_classifier_from_config
)


# Package metadata
__version__ = "2.0.0"
__author__ = "Insurance Document Classification Team"
__description__ = "Multi-modal transformer architecture for document classification"


# Public API
__all__ = [
    # Main components
    'LayoutLMv3PageEncoder',
    'MultiPageAggregator',
    'DocumentClassifier',
    
    # Helper components
    'MultiHeadAttentionPooling',
    'AttentionPooling',
    'ImprovedMultiPageAggregator',
    
    # Factory functions
    'create_classifier_from_config',
    'create_encoder_from_config',
    'create_aggregator_from_config',
    
    # Metadata
    '__version__',
]


def get_model_info():
    """
    Get information about available models
    
    Returns:
        Dictionary with model information
    """
    return {
        'version': __version__,
        'components': {
            'encoder': 'LayoutLMv3PageEncoder',
            'aggregator': 'MultiPageAggregator (Custom Transformer)',
            'classifier': 'DocumentClassifier'
        },
        'pretrained_models': {
            'layoutlmv3': 'microsoft/layoutlmv3-base',
            'aggregator': 'Custom PyTorch Transformer (not pretrained)'
        },
        'architecture': {
            'page_encoder_dim': 768,
            'aggregator_dim': 768,
            'classifier_input': 768
        },
        'features': [
            'Multi-modal page encoding',
            'Cross-page relationship modeling',
            'Hierarchical attention mechanism',
            'Token-level explainability',
            'Page-level importance scoring',
            'Confidence-based predictions'
        ]
    }


def print_architecture_summary():
    """Print a summary of the model architecture"""
    print("=" * 70)
    print("INSURANCE DOCUMENT CLASSIFICATION - MODEL ARCHITECTURE")
    print("=" * 70)
    print("\n📋 ARCHITECTURE OVERVIEW\n")
    print("  Input: Multi-page document (PDF or images)")
    print("         ↓")
    print("  1. Page-Level Encoder (LayoutLMv3)")
    print("     - Processes each page independently")
    print("     - Fuses text, layout, and visual features")
    print("     - Output: [num_pages, 768]")
    print("         ↓")
    print("  2. Multi-Page Aggregator (Custom Transformer)")
    print("     - Models cross-page relationships")
    print("     - 4-layer transformer with 8 attention heads")
    print("     - Attention-based pooling")
    print("     - Output: [768]")
    print("         ↓")
    print("  3. Classification Head")
    print("     - 3-layer MLP with LayerNorm and Dropout")
    print("     - Output: Class probabilities")
    print("\n📊 EXPLAINABILITY FEATURES\n")
    print("  - Token-level attention scores")
    print("  - Page importance weights")
    print("  - Confidence levels (High/Medium/Low)")
    print("  - Attention heatmap visualizations")
    print("\n⚙️  KEY IMPROVEMENTS\n")
    print("  ✓ Custom transformer (replaced problematic MiniLM)")
    print("  ✓ No dimensionality reduction (768→768)")
    print("  ✓ Proper gradient flow for training")
    print("  ✓ Checkpoint save/load functionality")
    print("  ✓ Input validation and error handling")
    print("\n" + "=" * 70)
    print(f"Version: {__version__}")
    print("=" * 70 + "\n")


# Convenience function for quick initialization
def quick_init(
    config_path: str = "config.yaml",
    checkpoint_path: str = None,
    device: str = "cpu"
):
    """
    Quick initialization of classifier with config and checkpoint
    
    Args:
        config_path: Path to configuration file
        checkpoint_path: Path to trained model checkpoint
        device: Device to use ('cpu' or 'cuda')
    
    Returns:
        Initialized and loaded DocumentClassifier
    
    Example:
        >>> classifier = quick_init(
        ...     config_path="config.yaml",
        ...     checkpoint_path="checkpoints/best_model.pth",
        ...     device="cuda"
        ... )
        >>> # Ready for inference
    """
    import yaml
    from pathlib import Path
    
    # Load config
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create classifier
    classifier = create_classifier_from_config(config, device=device)
    
    # Load checkpoint if provided
    if checkpoint_path:
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        classifier.load_checkpoint(checkpoint_path)
        print(f"✓ Loaded checkpoint: {checkpoint_path}")
    else:
        print("⚠️  No checkpoint loaded. Model is UNTRAINED!")
    
    # Set to eval mode
    classifier.eval()
    
    return classifier


# Optional: Print architecture summary when package is imported
if __name__ != "__main__":
    # Only print in interactive mode or when explicitly imported
    pass
else:
    # Print when module is run directly
    print_architecture_summary()
    info = get_model_info()
    print("\n📚 Model Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
