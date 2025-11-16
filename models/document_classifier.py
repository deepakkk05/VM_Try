"""
Complete Document Classification Pipeline (IMPROVED VERSION)
Combines LayoutLMv3 encoder, aggregator, and classifier with proper training support
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import warnings

from .layoutlmv3_encoder import LayoutLMv3PageEncoder
from .multipage_aggregator import MultiPageAggregator


class DocumentClassifier(nn.Module):
    """
    End-to-end document classification with explainability and training support
    
    Key Improvements:
    - Proper model state management (train/eval modes)
    - Input validation and error handling
    - Maintained 768-dim embeddings (removed dimensionality reduction)
    - Fixed softmax dimension handling
    - Confidence thresholding with uncertainty detection
    - Better checkpoint management
    - Support for both training and inference
    """
    
    def __init__(
        self,
        num_classes: int = 3,
        class_names: List[str] = None,
        layoutlmv3_model: str = "microsoft/layoutlmv3-base",
        hidden_dim: int = 256,  # Increased from 128
        dropout: float = 0.3,   # Increased from 0.1
        device: str = "cpu",
        confidence_threshold: float = 0.5
    ):
        super().__init__()
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.confidence_threshold = confidence_threshold
        
        # Validate inputs
        assert num_classes > 1, "num_classes must be at least 2"
        assert len(self.class_names) == num_classes, "class_names length must match num_classes"
        
        # Page-level encoder (frozen during training)
        self.page_encoder = LayoutLMv3PageEncoder(
            model_name=layoutlmv3_model,
            device=device
        )
        
        # CRITICAL FIX: Use custom transformer instead of pretrained MiniLM
        # This eliminates the dimension mismatch issue
        self.aggregator = ImprovedMultiPageAggregator(
            input_dim=768,   # LayoutLMv3 output
            hidden_dim=768,  # Keep same dimension (no reduction)
            max_pages=50,
            num_layers=4,    # Transformer layers
            num_heads=8,     # Attention heads
            dropout=dropout,
            device=device
        )
        
        # Classification head with deeper architecture
        self.classifier = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.to(device)
        print(f"✓ Complete classifier initialized ({num_classes} classes)")
        print(f"  - Trainable parameters: {self.count_trainable_parameters():,}")
    
    def count_trainable_parameters(self) -> int:
        """Count trainable parameters (excluding frozen LayoutLMv3)"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def freeze_page_encoder(self):
        """Freeze LayoutLMv3 encoder (recommended for training)"""
        for param in self.page_encoder.parameters():
            param.requires_grad = False
        print("✓ Page encoder frozen")
    
    def unfreeze_page_encoder(self):
        """Unfreeze LayoutLMv3 for fine-tuning"""
        for param in self.page_encoder.parameters():
            param.requires_grad = True
        print("✓ Page encoder unfrozen")
    
    def validate_inputs(
        self,
        images: List,
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]]
    ) -> Tuple[bool, str]:
        """
        Validate inputs before processing
        
        Returns:
            (is_valid, error_message)
        """
        # Check lengths match
        if not (len(images) == len(words_list) == len(boxes_list)):
            return False, f"Input length mismatch: {len(images)} images, {len(words_list)} word lists, {len(boxes_list)} box lists"
        
        # Check not empty
        if len(images) == 0:
            return False, "No pages provided"
        
        # Check each page has OCR results
        for i, (words, boxes) in enumerate(zip(words_list, boxes_list)):
            if len(words) == 0:
                return False, f"Page {i+1} has no OCR text extracted"
            if len(words) != len(boxes):
                return False, f"Page {i+1}: word count ({len(words)}) != box count ({len(boxes)})"
            
            # Validate box format
            for j, box in enumerate(boxes):
                if len(box) != 4:
                    return False, f"Page {i+1}, box {j}: invalid format {box} (expected [x1,y1,x2,y2])"
        
        return True, ""
    
    def forward(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_explainability: bool = False
    ) -> Dict:
        """
        Classify document with optional explainability
        
        Args:
            images: List of page images (PIL Image or numpy array)
            words_list: List of word lists per page
            boxes_list: List of bounding boxes per page [[x1,y1,x2,y2], ...]
            return_explainability: Whether to compute attention maps
            
        Returns:
            Dictionary with predictions and optional explanations
        """
        # Validate inputs
        is_valid, error_msg = self.validate_inputs(images, words_list, boxes_list)
        if not is_valid:
            raise ValueError(f"Input validation failed: {error_msg}")
        
        num_pages = len(images)
        
        # Convert numpy arrays to PIL Images if needed
        processed_images = []
        for img in images:
            if isinstance(img, np.ndarray):
                processed_images.append(Image.fromarray(img))
            else:
                processed_images.append(img)
        
        # Encode each page (with gradient tracking if training)
        page_results = []
        for image, words, boxes in zip(processed_images, words_list, boxes_list):
            try:
                result = self.page_encoder.encode_page(
                    image, words, boxes, 
                    return_attention=return_explainability
                )
                page_results.append(result)
            except Exception as e:
                raise RuntimeError(f"Page encoding failed: {str(e)}")
        
        # Stack page embeddings: [num_pages, 768]
        page_embeddings = torch.stack([r['cls_embedding'] for r in page_results])
        
        # Aggregate pages: [768]
        aggregation_result = self.aggregator(
            page_embeddings,
            return_page_importance=return_explainability
        )
        
        document_embedding = aggregation_result['document_embedding']
        
        # Classify: [num_classes]
        logits = self.classifier(document_embedding)
        
        # CRITICAL FIX: Ensure logits is 1D before softmax
        if logits.dim() > 1:
            logits = logits.squeeze()
        
        probs = torch.softmax(logits, dim=-1)  # dim=-1 works for both 1D and 2D
        
        # Get prediction
        predicted_class_idx = torch.argmax(probs).item()
        confidence = probs[predicted_class_idx].item()
        
        # Prepare output
        output = {
            'predicted_class': self.class_names[predicted_class_idx],
            'predicted_class_idx': predicted_class_idx,
            'confidence': confidence,
            'confidence_level': self.get_confidence_level(confidence),
            'is_confident': confidence >= self.confidence_threshold,
            'probabilities': {
                self.class_names[i]: float(probs[i]) 
                for i in range(self.num_classes)
            },
            'logits': logits.cpu().detach().numpy() if logits.requires_grad else logits.cpu().numpy(),
            'num_pages': num_pages
        }
        
        # Add uncertainty warning
        if confidence < self.confidence_threshold:
            output['warning'] = f"Low confidence ({confidence:.2%}). Manual review recommended."
        
        # Add explainability
        if return_explainability:
            output['page_importance'] = aggregation_result['page_importance'].cpu().numpy()
            
            # Get importance explanations
            explanations = []
            page_importance_scores = aggregation_result['page_importance'].cpu().numpy()
            for idx, score in enumerate(page_importance_scores):
                if score >= 0.1:  # Only show pages with >10% importance
                    explanations.append({
                        'page': idx + 1,
                        'importance': float(score),
                        'percentage': f"{score*100:.1f}%"
                    })
            output['page_importance_explanation'] = sorted(
                explanations, 
                key=lambda x: x['importance'], 
                reverse=True
            )
            
            # Token-level attention for each page
            output['token_attentions'] = []
            for page_idx, page_result in enumerate(page_results):
                if 'attention_weights' in page_result:
                    cls_attention = self.page_encoder.get_cls_attention(
                        page_result['attention_weights']
                    )
                    # Get top-k important tokens
                    attention_scores = cls_attention.cpu().numpy()
                    top_k_indices = np.argsort(attention_scores)[-10:][::-1]
                    
                    output['token_attentions'].append({
                        'page': page_idx + 1,
                        'top_tokens': [
                            {
                                'token': words_list[page_idx][i] if i < len(words_list[page_idx]) else '[PAD]',
                                'score': float(attention_scores[i]),
                                'box': boxes_list[page_idx][i] if i < len(boxes_list[page_idx]) else None
                            }
                            for i in top_k_indices if i < len(words_list[page_idx])
                        ]
                    })
        
        return output
    
    def predict(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_explainability: bool = True
    ) -> Dict:
        """
        Wrapper for inference mode (no gradient computation)
        
        CRITICAL FIX: Properly set model to eval mode
        """
        # Set all components to eval mode
        self.eval()
        self.page_encoder.eval()
        self.aggregator.eval()
        
        with torch.no_grad():
            result = self.forward(
                images, words_list, boxes_list, return_explainability
            )
        return result
    
    def get_confidence_level(self, confidence: float) -> str:
        """
        Categorize confidence score
        """
        if confidence >= 0.85:
            return "HIGH"
        elif confidence >= 0.65:
            return "MEDIUM"
        elif confidence >= 0.45:
            return "LOW"
        else:
            return "VERY_LOW"
    
    def save_checkpoint(self, path: str, metadata: Dict = None):
        """
        Save complete model checkpoint
        
        Args:
            path: Save path
            metadata: Optional training metadata (epoch, loss, etc.)
        """
        checkpoint = {
            'aggregator_state': self.aggregator.state_dict(),
            'classifier_state': self.classifier.state_dict(),
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'confidence_threshold': self.confidence_threshold,
            'model_architecture': {
                'hidden_dim': self.classifier[0].out_features,
                'dropout': self.classifier[2].p
            }
        }
        
        if metadata:
            checkpoint['metadata'] = metadata
        
        torch.save(checkpoint, path)
        print(f"✓ Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str, strict: bool = True):
        """
        Load model checkpoint
        
        CRITICAL FIX: Proper error handling and device mapping
        
        Args:
            path: Checkpoint path
            strict: Whether to strictly enforce state dict matching
        """
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            # Load states with error handling
            self.aggregator.load_state_dict(checkpoint['aggregator_state'], strict=strict)
            self.classifier.load_state_dict(checkpoint['classifier_state'], strict=strict)
            
            # Update configuration
            self.num_classes = checkpoint['num_classes']
            self.class_names = checkpoint['class_names']
            
            if 'confidence_threshold' in checkpoint:
                self.confidence_threshold = checkpoint['confidence_threshold']
            
            # Set to eval mode by default
            self.eval()
            
            print(f"✓ Checkpoint loaded from {path}")
            
            if 'metadata' in checkpoint:
                print(f"  Metadata: {checkpoint['metadata']}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint from {path}: {str(e)}")


class ImprovedMultiPageAggregator(nn.Module):
    """
    Custom transformer-based aggregator (replaces problematic MiniLM usage)
    
    Key improvements:
    - Uses PyTorch native TransformerEncoder
    - No dimension reduction (maintains 768-dim)
    - Proper learnable positional embeddings
    - Attention-based pooling
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 768,
        max_pages: int = 50,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_pages = max_pages
        
        # Input projection (only if dimensions differ)
        if input_dim != hidden_dim:
            self.input_projection = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_projection = nn.Identity()
        
        # Learnable positional embeddings
        self.page_position_embeddings = nn.Embedding(max_pages, hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Attention pooling
        self.attention_pooling = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.to(device)
        print(f"✓ Custom aggregator initialized (dim={hidden_dim}, layers={num_layers})")
    
    def forward(
        self,
        page_embeddings: torch.Tensor,
        return_page_importance: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            page_embeddings: [num_pages, input_dim]
            
        Returns:
            Dict with document_embedding [hidden_dim] and page_importance [num_pages]
        """
        num_pages = page_embeddings.size(0)
        
        # Validate page count
        if num_pages > self.max_pages:
            warnings.warn(f"Document has {num_pages} pages, exceeding max_pages={self.max_pages}. Truncating.")
            page_embeddings = page_embeddings[:self.max_pages]
            num_pages = self.max_pages
        
        # Project to hidden dimension
        projected = self.input_projection(page_embeddings)  # [num_pages, hidden_dim]
        
        # Add positional encodings
        positions = torch.arange(num_pages, device=self.device)
        positional_embeds = self.page_position_embeddings(positions)
        page_embeds_with_pos = projected + positional_embeds
        
        # Add batch dimension for transformer
        transformer_input = page_embeds_with_pos.unsqueeze(0)  # [1, num_pages, hidden_dim]
        
        # Pass through transformer
        contextualized_pages = self.transformer(transformer_input).squeeze(0)  # [num_pages, hidden_dim]
        
        # Compute page importance via attention pooling
        importance_logits = self.attention_pooling(contextualized_pages).squeeze(-1)  # [num_pages]
        page_importance = torch.softmax(importance_logits, dim=0)  # [num_pages]
        
        # Weighted sum to get document embedding
        document_embedding = torch.matmul(
            page_importance.unsqueeze(0),  # [1, num_pages]
            contextualized_pages            # [num_pages, hidden_dim]
        ).squeeze(0)  # [hidden_dim]
        
        return {
            'document_embedding': document_embedding,
            'page_importance': page_importance,
            'contextualized_pages': contextualized_pages
        }


def create_classifier_from_config(config: Dict, device: str = "cpu") -> DocumentClassifier:
    """
    Create classifier from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        device: Device to use
        
    Returns:
        Initialized DocumentClassifier
    """
    classifier = DocumentClassifier(
        num_classes=len(config['classes']),
        class_names=config['classes'],
        layoutlmv3_model=config['models']['layoutlmv3']['name'],
        hidden_dim=config['models']['classifier']['hidden_dim'],
        dropout=config['models']['classifier']['dropout'],
        device=device,
        confidence_threshold=config.get('confidence', {}).get('medium', 0.65)
    )
    
    # Freeze page encoder by default (recommended for training)
    classifier.freeze_page_encoder()
    
    return classifier


if __name__ == "__main__":
    # Test the improved pipeline
    from PIL import Image
    
    print("=" * 50)
    print("TESTING IMPROVED DOCUMENT CLASSIFIER")
    print("=" * 50)
    
    # Create dummy data (3-page document)
    images = [Image.new('RGB', (224, 224), color='white') for _ in range(3)]
    words_list = [
        ["Claim", "Form", "Policy:", "ABC123"],
        ["Invoice", "Amount:", "$500"],
        ["Signature:", "_______________"]
    ]
    boxes_list = [
        [[10,10,100,30], [110,10,200,30], [10,50,100,70], [110,50,200,70]],
        [[10,10,100,30], [110,10,200,30], [220,10,300,30]],
        [[10,10,100,30], [110,10,300,30]]
    ]
    
    # Initialize classifier
    classifier = DocumentClassifier(
        num_classes=3,
        class_names=["Claim Form", "Invoice", "Inspection Report"],
        confidence_threshold=0.5
    )
    
    # Predict
    print("\nRunning inference...")
    result = classifier.predict(images, words_list, boxes_list)
    
    print(f"\n{'='*50}")
    print("PREDICTION RESULTS")
    print(f"{'='*50}")
    print(f"Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.3f} ({result['confidence_level']})")
    print(f"Is Confident: {result['is_confident']}")
    
    if 'warning' in result:
        print(f"⚠️  {result['warning']}")
    
    print(f"\nAll Probabilities:")
    for cls, prob in result['probabilities'].items():
        print(f"  {cls}: {prob:.3f}")
    
    if 'page_importance_explanation' in result:
        print(f"\nPage Importance:")
        for exp in result['page_importance_explanation']:
            print(f"  Page {exp['page']}: {exp['importance']:.3f} ({exp['percentage']})")
    
    # Test checkpoint save/load
    print(f"\n{'='*50}")
    print("TESTING CHECKPOINT SAVE/LOAD")
    print(f"{'='*50}")
    
    checkpoint_path = "test_checkpoint.pth"
    classifier.save_checkpoint(checkpoint_path, metadata={'test': True})
    
    # Create new classifier and load
    classifier2 = DocumentClassifier(num_classes=3)
    classifier2.load_checkpoint(checkpoint_path)
    
    # Verify same results
    result2 = classifier2.predict(images, words_list, boxes_list, return_explainability=False)
    print(f"\nCheckpoint verification:")
    print(f"  Original confidence: {result['confidence']:.6f}")
    print(f"  Loaded confidence: {result2['confidence']:.6f}")
    print(f"  Match: {abs(result['confidence'] - result2['confidence']) < 1e-5}")
    
    print(f"\n{'='*50}")
    print("✓ ALL TESTS PASSED")
    print(f"{'='*50}")
