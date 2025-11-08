"""
LayoutLMv3 Page Encoder Module
Extracts rich multi-modal representations from document pages
"""

import torch
import torch.nn as nn
from transformers import LayoutLMv3Processor, LayoutLMv3Model
from typing import Dict, List, Tuple, Optional
import numpy as np


class LayoutLMv3PageEncoder(nn.Module):
    """
    Encodes single document pages using LayoutLMv3
    Fuses text, layout, and visual information
    """
    
    def __init__(self, model_name: str = "microsoft/layoutlmv3-base", device: str = "cpu"):
        super().__init__()
        self.device = device
        
        # Load pre-trained LayoutLMv3
        print(f"Loading LayoutLMv3 from {model_name}...")
        self.processor = LayoutLMv3Processor.from_pretrained(
            model_name, 
            apply_ocr=False  # We use external OCR (PaddleOCR)
        )
        self.model = LayoutLMv3Model.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        
        self.hidden_size = self.model.config.hidden_size
        print(f"✓ LayoutLMv3 loaded (hidden_size={self.hidden_size})")
    
    def encode_page(
        self, 
        image: np.ndarray,
        words: List[str],
        boxes: List[List[int]],
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a single document page
        
        Args:
            image: PIL Image or numpy array (H, W, 3)
            words: List of OCR words
            boxes: List of bounding boxes [[x1,y1,x2,y2], ...]
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with:
                - cls_embedding: [hidden_size] - Page-level representation
                - token_embeddings: [seq_len, hidden_size] - Token representations
                - attention_weights: [num_layers, num_heads, seq_len, seq_len] (optional)
        """
        
        # Prepare inputs
        encoding = self.processor(
            images=image,
            text=words,
            boxes=boxes,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512
        )
        
        # Move to device
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(
                **encoding,
                output_attentions=return_attention
            )
        
        result = {
            'cls_embedding': outputs.last_hidden_state[:, 0, :].squeeze(0),  # [hidden_size]
            'token_embeddings': outputs.last_hidden_state.squeeze(0),  # [seq_len, hidden_size]
            'input_ids': encoding['input_ids'].squeeze(0),
            'bbox': encoding['bbox'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
        
        if return_attention:
            result['attention_weights'] = outputs.attentions  # Tuple of tensors
        
        return result
    
    def batch_encode_pages(
        self,
        images: List[np.ndarray],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_attention: bool = False
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Encode multiple pages in batch
        
        Args:
            images: List of images
            words_list: List of word lists per page
            boxes_list: List of box lists per page
            return_attention: Whether to return attention weights
            
        Returns:
            List of encoding dictionaries
        """
        results = []
        for image, words, boxes in zip(images, words_list, boxes_list):
            result = self.encode_page(image, words, boxes, return_attention)
            results.append(result)
        
        return results
    
    def get_attention_rollout(self, attention_weights: Tuple[torch.Tensor]) -> torch.Tensor:
        """
        Compute attention rollout across all layers
        
        Args:
            attention_weights: Tuple of [batch, num_heads, seq_len, seq_len]
            
        Returns:
            Rolled attention matrix [seq_len, seq_len]
        """
        num_layers = len(attention_weights)
        
        # Average attention heads for each layer
        attention_matrices = []
        for layer_attention in attention_weights:
            # layer_attention: [1, num_heads, seq_len, seq_len]
            avg_attention = layer_attention.mean(dim=1).squeeze(0)  # [seq_len, seq_len]
            attention_matrices.append(avg_attention)
        
        # Add residual connections and normalize
        rollout = torch.eye(attention_matrices[0].size(0), device=self.device)
        
        for attention in attention_matrices:
            # Add identity matrix (residual connection)
            attention_with_residual = attention + torch.eye(
                attention.size(0), 
                device=self.device
            )
            
            # Normalize
            attention_with_residual = attention_with_residual / attention_with_residual.sum(dim=-1, keepdim=True)
            
            # Matrix multiplication for rollout
            rollout = torch.matmul(attention_with_residual, rollout)
        
        return rollout
    
    def get_cls_attention(
        self, 
        attention_weights: Tuple[torch.Tensor]
    ) -> torch.Tensor:
        """
        Get attention from [CLS] token to all other tokens
        
        Args:
            attention_weights: Tuple of attention tensors
            
        Returns:
            Attention scores [seq_len]
        """
        rollout = self.get_attention_rollout(attention_weights)
        cls_attention = rollout[0, :]  # Attention from [CLS] to all tokens
        
        return cls_attention


if __name__ == "__main__":
    # Test the encoder
    from PIL import Image
    import numpy as np
    
    # Create dummy data
    dummy_image = Image.new('RGB', (224, 224), color='white')
    dummy_words = ["Policy", "Number", ":", "123456"]
    dummy_boxes = [[10, 10, 100, 30], [110, 10, 200, 30], 
                    [210, 10, 230, 30], [240, 10, 320, 30]]
    
    # Initialize encoder
    encoder = LayoutLMv3PageEncoder()
    
    # Encode page
    result = encoder.encode_page(
        dummy_image, 
        dummy_words, 
        dummy_boxes, 
        return_attention=True
    )
    
    print(f"CLS embedding shape: {result['cls_embedding'].shape}")
    print(f"Token embeddings shape: {result['token_embeddings'].shape}")
    print(f"Number of attention layers: {len(result['attention_weights'])}")
    
    # Test attention rollout
    cls_attention = encoder.get_cls_attention(result['attention_weights'])
    print(f"CLS attention shape: {cls_attention.shape}")
    print(f"CLS attention scores: {cls_attention[:10]}")