"""
Complete Document Classification Pipeline
Combines LayoutLMv3 encoder, aggregator, and classifier
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
import numpy as np
from .layoutlmv3_encoder import LayoutLMv3PageEncoder
from .multipage_aggregator import MultiPageAggregator


class DocumentClassifier(nn.Module):
    """
    End-to-end document classification with explainability
    """
    
    def __init__(
        self,
        num_classes: int = 3,
        class_names: List[str] = None,
        layoutlmv3_model: str = "microsoft/layoutlmv3-base",
        aggregator_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        hidden_dim: int = 128,
        dropout: float = 0.1,
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Page-level encoder
        self.page_encoder = LayoutLMv3PageEncoder(
            model_name=layoutlmv3_model,
            device=device
        )
        
        # Multi-page aggregator
        self.aggregator = MultiPageAggregator(
            model_name=aggregator_model,
            input_dim=768,  # LayoutLMv3 hidden size
            output_dim=384,  # MiniLM hidden size
            device=device
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(384, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.to(device)
        print(f"✓ Complete classifier initialized ({num_classes} classes)")
    
    def forward(
        self,
        images: List[np.ndarray],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_explainability: bool = False
    ) -> Dict:
        """
        Classify document with optional explainability
        
        Args:
            images: List of page images
            words_list: List of word lists per page
            boxes_list: List of bounding boxes per page
            return_explainability: Whether to compute attention maps
            
        Returns:
            Dictionary with predictions and optional explanations
        """
        num_pages = len(images)
        
        # Encode each page
        page_results = []
        for image, words, boxes in zip(images, words_list, boxes_list):
            result = self.page_encoder.encode_page(
                image, words, boxes, 
                return_attention=return_explainability
            )
            page_results.append(result)
        
        # Stack page embeddings
        page_embeddings = torch.stack([r['cls_embedding'] for r in page_results])
        
        # Aggregate pages
        aggregation_result = self.aggregator(
            page_embeddings,
            return_page_importance=return_explainability
        )
        
        document_embedding = aggregation_result['document_embedding']
        
        # Classify
        logits = self.classifier(document_embedding)
        probs = torch.softmax(logits, dim=0)
        
        # Prepare output
        predicted_class = torch.argmax(probs).item()
        confidence = probs[predicted_class].item()
        
        output = {
            'predicted_class': self.class_names[predicted_class],
            'predicted_class_idx': predicted_class,
            'confidence': confidence,
            'probabilities': {
                self.class_names[i]: float(probs[i]) 
                for i in range(self.num_classes)
            },
            'logits': logits.cpu().detach().numpy(),
            'num_pages': num_pages
        }
        
        # Add explainability
        if return_explainability:
            output['page_importance'] = aggregation_result['page_importance'].cpu().numpy()
            output['page_importance_explanation'] = self.aggregator.get_page_importance_explanation(
                aggregation_result['page_importance']
            )
            
            # Token-level attention for each page
            output['token_attentions'] = []
            for page_idx, page_result in enumerate(page_results):
                if 'attention_weights' in page_result:
                    cls_attention = self.page_encoder.get_cls_attention(
                        page_result['attention_weights']
                    )
                    output['token_attentions'].append({
                        'page': page_idx + 1,
                        'attention_scores': cls_attention.cpu().numpy(),
                        'tokens': words_list[page_idx],
                        'boxes': boxes_list[page_idx]
                    })
        
        return output
    
    def predict(
        self,
        images: List[np.ndarray],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_explainability: bool = True
    ) -> Dict:
        """
        Wrapper for inference mode
        """
        self.eval()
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
            return "VERY LOW"
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'aggregator_state': self.aggregator.state_dict(),
            'classifier_state': self.classifier.state_dict(),
            'num_classes': self.num_classes,
            'class_names': self.class_names
        }, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.aggregator.load_state_dict(checkpoint['aggregator_state'])
        self.classifier.load_state_dict(checkpoint['classifier_state'])
        self.num_classes = checkpoint['num_classes']
        self.class_names = checkpoint['class_names']
        print(f"Checkpoint loaded from {path}")


def create_classifier_from_config(config: Dict, device: str = "cpu") -> DocumentClassifier:
    """
    Create classifier from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        device: Device to use
        
    Returns:
        Initialized DocumentClassifier
    """
    return DocumentClassifier(
        num_classes=len(config['classes']),
        class_names=config['classes'],
        layoutlmv3_model=config['models']['layoutlmv3']['name'],
        aggregator_model=config['models']['aggregator']['name'],
        hidden_dim=config['models']['classifier']['hidden_dim'],
        dropout=config['models']['classifier']['dropout'],
        device=device
    )


if __name__ == "__main__":
    # Test the complete pipeline
    from PIL import Image
    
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
        class_names=["Claim Form", "Invoice", "Inspection Report"]
    )
    
    # Predict
    result = classifier.predict(images, words_list, boxes_list)
    
    print(f"\nPrediction Results:")
    print(f"  Class: {result['predicted_class']}")
    print(f"  Confidence: {result['confidence']:.3f}")
    print(f"  Confidence Level: {classifier.get_confidence_level(result['confidence'])}")
    print(f"\nAll Probabilities:")
    for cls, prob in result['probabilities'].items():
        print(f"  {cls}: {prob:.3f}")
    
    if 'page_importance_explanation' in result:
        print(f"\nPage Importance:")
        for exp in result['page_importance_explanation']:
            print(f"  Page {exp['page']}: {exp['importance']:.3f} - {exp['reason']}")