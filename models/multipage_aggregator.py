"""
Multi-Page Aggregation Module
Uses transformer to model cross-page relationships
"""

import torch
import torch.nn as nn
from transformers import AutoModel
from typing import Dict, List, Optional, Tuple


class MultiPageAggregator(nn.Module):
    """
    Aggregates page-level embeddings into document-level representation
    Uses pre-trained MiniLM transformer with attention pooling
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        input_dim: int = 768,
        output_dim: int = 384,
        max_pages: int = 50,
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_pages = max_pages
        
        # Load pre-trained transformer
        print(f"Loading aggregator model from {model_name}...")
        self.transformer = AutoModel.from_pretrained(model_name)
        self.transformer.to(device)
        
        # Projection layer (768 → 384)
        self.projection = nn.Linear(input_dim, output_dim)
        
        # Learnable positional embeddings for pages
        self.page_position_embeddings = nn.Embedding(max_pages, output_dim)
        
        # Attention pooling layer
        self.attention_pooling = nn.Linear(output_dim, 1)
        
        self.to(device)
        print(f"✓ Aggregator loaded (output_dim={output_dim})")
    
    def forward(
        self,
        page_embeddings: torch.Tensor,
        return_page_importance: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate page embeddings into document embedding
        
        Args:
            page_embeddings: [num_pages, input_dim]
            return_page_importance: Whether to return page importance scores
            
        Returns:
            Dictionary with:
                - document_embedding: [output_dim]
                - page_importance: [num_pages] (optional)
                - contextualized_pages: [num_pages, output_dim] (optional)
        """
        num_pages = page_embeddings.size(0)
        
        # Project to output dimension
        projected = self.projection(page_embeddings)  # [num_pages, output_dim]
        
        # Add positional encodings
        positions = torch.arange(num_pages, device=self.device)
        positional_embeds = self.page_position_embeddings(positions)
        page_embeds_with_pos = projected + positional_embeds
        
        # Prepare for transformer (add batch dimension)
        transformer_input = page_embeds_with_pos.unsqueeze(0)  # [1, num_pages, output_dim]
        
        # Pass through transformer
        attention_mask = torch.ones(1, num_pages, device=self.device)
        outputs = self.transformer(
            inputs_embeds=transformer_input,
            attention_mask=attention_mask,
            output_attentions=return_page_importance
        )
        
        contextualized_pages = outputs.last_hidden_state.squeeze(0)  # [num_pages, output_dim]
        
        # Attention pooling
        importance_logits = self.attention_pooling(contextualized_pages)  # [num_pages, 1]
        page_importance = torch.softmax(importance_logits.squeeze(-1), dim=0)  # [num_pages]
        
        # Weighted sum
        document_embedding = torch.matmul(
            page_importance.unsqueeze(0),  # [1, num_pages]
            contextualized_pages  # [num_pages, output_dim]
        ).squeeze(0)  # [output_dim]
        
        result = {
            'document_embedding': document_embedding,
            'page_importance': page_importance,
            'contextualized_pages': contextualized_pages
        }
        
        if return_page_importance and outputs.attentions is not None:
            # Extract cross-page attention from last layer
            last_layer_attention = outputs.attentions[-1]  # [1, num_heads, num_pages, num_pages]
            avg_attention = last_layer_attention.mean(dim=1).squeeze(0)  # [num_pages, num_pages]
            result['cross_page_attention'] = avg_attention
        
        return result
    
    def get_page_importance_explanation(
        self,
        page_importance: torch.Tensor,
        threshold: float = 0.15
    ) -> List[Dict]:
        """
        Generate human-readable page importance explanations
        
        Args:
            page_importance: [num_pages]
            threshold: Minimum importance to report
            
        Returns:
            List of importance dicts
        """
        explanations = []
        
        for idx, score in enumerate(page_importance.cpu().numpy()):
            if score >= threshold:
                reason = self._infer_page_role(idx, len(page_importance), score)
                explanations.append({
                    'page': idx + 1,
                    'importance': float(score),
                    'reason': reason
                })
        
        return sorted(explanations, key=lambda x: x['importance'], reverse=True)
    
    def _infer_page_role(self, page_idx: int, total_pages: int, score: float) -> str:
        """Infer likely role of page based on position and importance"""
        if page_idx == 0:
            if score > 0.3:
                return "Primary document header"
            else:
                return "Cover page"
        elif page_idx == total_pages - 1:
            if score > 0.25:
                return "Signature/Authorization page"
            else:
                return "Final page"
        else:
            if score > 0.2:
                return "Key supporting document"
            else:
                return "Additional details"


class AttentionPooling(nn.Module):
    """
    Learnable attention-based pooling
    Alternative to mean/max pooling
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: [num_items, hidden_dim]
            
        Returns:
            pooled: [hidden_dim]
            weights: [num_items]
        """
        attention_scores = self.attention(embeddings)  # [num_items, 1]
        attention_weights = torch.softmax(attention_scores.squeeze(-1), dim=0)  # [num_items]
        
        pooled = torch.matmul(
            attention_weights.unsqueeze(0),  # [1, num_items]
            embeddings  # [num_items, hidden_dim]
        ).squeeze(0)  # [hidden_dim]
        
        return pooled, attention_weights


if __name__ == "__main__":
    # Test aggregator
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create dummy page embeddings (5 pages)
    num_pages = 5
    page_embeddings = torch.randn(num_pages, 768, device=device)
    
    # Initialize aggregator
    aggregator = MultiPageAggregator(device=device)
    
    # Forward pass
    result = aggregator(page_embeddings, return_page_importance=True)
    
    print(f"Document embedding shape: {result['document_embedding'].shape}")
    print(f"Page importance scores: {result['page_importance']}")
    print(f"Sum of importance: {result['page_importance'].sum()}")
    
    # Get explanations
    explanations = aggregator.get_page_importance_explanation(result['page_importance'])
    print(f"\nPage importance explanations:")
    for exp in explanations:
        print(f"  Page {exp['page']}: {exp['importance']:.3f} - {exp['reason']}")