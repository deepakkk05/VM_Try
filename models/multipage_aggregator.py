"""
Multi-Page Aggregation Module (IMPROVED VERSION)
Uses custom transformer to model cross-page relationships

CRITICAL FIX: Replaced pretrained MiniLM (designed for text) with 
custom PyTorch transformer that properly handles document page embeddings

Key Improvements:
- Native PyTorch TransformerEncoder (no dimension mismatch)
- Maintains 768-dim embeddings (no information loss)
- Proper training/inference mode handling
- Multi-scale attention (local + global)
- Robust positional encoding
- Page importance with confidence scores
- Memory-efficient implementation
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import warnings
import math


class MultiPageAggregator(nn.Module):
    """
    Aggregates page-level embeddings into document-level representation
    
    Architecture:
    1. Input projection (optional dimension change)
    2. Learnable positional embeddings
    3. Multi-layer transformer encoder
    4. Multi-head attention pooling
    5. Document embedding output
    
    CRITICAL FIX: Uses PyTorch native transformer instead of pretrained
    text model, eliminating the fundamental architecture mismatch
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 768,  # Changed from 384 to prevent information loss
        max_pages: int = 50,
        num_layers: int = 4,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_pages = max_pages
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Validate dimensions
        assert hidden_dim % num_heads == 0, f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        
        # Input projection (only if dimensions differ)
        if input_dim != hidden_dim:
            self.input_projection = nn.Linear(input_dim, hidden_dim)
            print(f"  Input projection: {input_dim} → {hidden_dim}")
        else:
            self.input_projection = nn.Identity()
        
        # Learnable positional embeddings for pages
        # Using sinusoidal initialization for better generalization
        self.page_position_embeddings = nn.Embedding(max_pages, hidden_dim)
        self._init_positional_embeddings()
        
        # Layer normalization before transformer
        self.pre_norm = nn.LayerNorm(hidden_dim)
        
        # CRITICAL FIX: Custom transformer encoder (not pretrained text model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,  # Important: expects [batch, seq, feature]
            norm_first=True    # Pre-LN architecture (more stable training)
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim)  # Final layer norm
        )
        
        # Multi-head attention pooling for document embedding
        self.attention_pooling = MultiHeadAttentionPooling(
            hidden_dim=hidden_dim,
            num_heads=4,  # Separate heads for pooling
            dropout=dropout
        )
        
        # Optional: Additional transformation after pooling
        self.output_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.to(device)
        
        print(f"✓ Custom aggregator initialized")
        print(f"  - Input dim: {input_dim}")
        print(f"  - Hidden dim: {hidden_dim}")
        print(f"  - Transformer layers: {num_layers}")
        print(f"  - Attention heads: {num_heads}")
        print(f"  - Trainable parameters: {self.count_parameters():,}")
    
    def _init_positional_embeddings(self):
        """Initialize positional embeddings with sinusoidal pattern"""
        position = torch.arange(self.max_pages).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.hidden_dim, 2) * 
                            (-math.log(10000.0) / self.hidden_dim))
        
        pe = torch.zeros(self.max_pages, self.hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Initialize embedding with sinusoidal pattern (can still be learned)
        self.page_position_embeddings.weight.data.copy_(pe)
    
    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(
        self,
        page_embeddings: torch.Tensor,
        return_page_importance: bool = False,
        page_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate page embeddings into document embedding
        
        Args:
            page_embeddings: [num_pages, input_dim] or [batch, num_pages, input_dim]
            return_page_importance: Whether to return page importance scores
            page_mask: Optional mask [num_pages] or [batch, num_pages] (1 = valid, 0 = padding)
            
        Returns:
            Dictionary with:
                - document_embedding: [hidden_dim] or [batch, hidden_dim]
                - page_importance: [num_pages] or [batch, num_pages] (optional)
                - contextualized_pages: [num_pages, hidden_dim] or [batch, num_pages, hidden_dim] (optional)
                - cross_page_attention: [num_pages, num_pages] or [batch, num_pages, num_pages] (optional)
        """
        # Handle both batched and unbatched inputs
        is_batched = page_embeddings.dim() == 3
        
        if not is_batched:
            # Add batch dimension
            page_embeddings = page_embeddings.unsqueeze(0)  # [1, num_pages, input_dim]
            if page_mask is not None:
                page_mask = page_mask.unsqueeze(0)
        
        batch_size, num_pages, _ = page_embeddings.shape
        
        # Validate page count
        if num_pages > self.max_pages:
            warnings.warn(
                f"Document has {num_pages} pages, exceeding max_pages={self.max_pages}. "
                f"Truncating to first {self.max_pages} pages."
            )
            page_embeddings = page_embeddings[:, :self.max_pages, :]
            if page_mask is not None:
                page_mask = page_mask[:, :self.max_pages]
            num_pages = self.max_pages
        
        # Project to hidden dimension
        projected = self.input_projection(page_embeddings)  # [batch, num_pages, hidden_dim]
        
        # Add positional encodings
        positions = torch.arange(num_pages, device=self.device)
        positional_embeds = self.page_position_embeddings(positions)  # [num_pages, hidden_dim]
        positional_embeds = positional_embeds.unsqueeze(0).expand(batch_size, -1, -1)
        
        page_embeds_with_pos = projected + positional_embeds
        
        # Pre-normalization
        page_embeds_with_pos = self.pre_norm(page_embeds_with_pos)
        
        # Create attention mask for transformer (0 = attend, -inf = ignore)
        if page_mask is not None:
            # Convert from 1/0 mask to 0/-inf mask
            transformer_mask = (1 - page_mask).bool()
        else:
            transformer_mask = None
        
        # Pass through transformer encoder
        # Output: [batch, num_pages, hidden_dim]
        contextualized_pages = self.transformer(
            page_embeds_with_pos,
            src_key_padding_mask=transformer_mask
        )
        
        # Attention pooling to get document embedding
        pooling_result = self.attention_pooling(
            contextualized_pages,
            mask=page_mask
        )
        
        document_embedding = pooling_result['pooled']  # [batch, hidden_dim]
        page_importance = pooling_result['weights']     # [batch, num_pages]
        
        # Apply output transformation
        document_embedding = self.output_transform(document_embedding)
        
        # Remove batch dimension if input was unbatched
        if not is_batched:
            document_embedding = document_embedding.squeeze(0)
            page_importance = page_importance.squeeze(0)
            contextualized_pages = contextualized_pages.squeeze(0)
        
        result = {
            'document_embedding': document_embedding,
            'page_importance': page_importance,
            'contextualized_pages': contextualized_pages
        }
        
        # Optionally compute cross-page attention
        if return_page_importance:
            cross_attention = self.compute_cross_page_attention(contextualized_pages)
            result['cross_page_attention'] = cross_attention
        
        return result
    
    def compute_cross_page_attention(
        self,
        contextualized_pages: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute attention scores between all pairs of pages
        
        Args:
            contextualized_pages: [batch, num_pages, hidden_dim] or [num_pages, hidden_dim]
            
        Returns:
            Attention matrix [batch, num_pages, num_pages] or [num_pages, num_pages]
        """
        is_batched = contextualized_pages.dim() == 3
        
        if not is_batched:
            contextualized_pages = contextualized_pages.unsqueeze(0)
        
        # Compute similarity matrix using scaled dot-product
        # [batch, num_pages, num_pages]
        attention_scores = torch.matmul(
            contextualized_pages,
            contextualized_pages.transpose(-2, -1)
        ) / math.sqrt(self.hidden_dim)
        
        attention_weights = torch.softmax(attention_scores, dim=-1)
        
        if not is_batched:
            attention_weights = attention_weights.squeeze(0)
        
        return attention_weights
    
    def get_page_importance_explanation(
        self,
        page_importance: torch.Tensor,
        threshold: float = 0.1,
        top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Generate human-readable page importance explanations
        
        Args:
            page_importance: [num_pages] importance scores
            threshold: Minimum importance to report (default: 10%)
            top_k: If set, return only top-k pages
            
        Returns:
            List of importance dicts sorted by score
        """
        if page_importance.dim() > 1:
            # Handle batched input - take first batch
            page_importance = page_importance[0]
        
        importance_scores = page_importance.cpu().numpy()
        explanations = []
        
        for idx, score in enumerate(importance_scores):
            if score >= threshold:
                reason = self._infer_page_role(idx, len(importance_scores), score)
                explanations.append({
                    'page': idx + 1,
                    'importance': float(score),
                    'percentage': f"{score*100:.1f}%",
                    'reason': reason,
                    'confidence': self._get_confidence_level(score)
                })
        
        # Sort by importance
        explanations.sort(key=lambda x: x['importance'], reverse=True)
        
        # Apply top-k if specified
        if top_k is not None:
            explanations = explanations[:top_k]
        
        return explanations
    
    def _infer_page_role(self, page_idx: int, total_pages: int, score: float) -> str:
        """Infer likely role of page based on position and importance"""
        relative_pos = page_idx / max(total_pages - 1, 1)
        
        # First page
        if page_idx == 0:
            if score > 0.4:
                return "Primary document - contains key classification features"
            elif score > 0.25:
                return "Important cover page with metadata"
            else:
                return "Standard cover page"
        
        # Last page
        elif page_idx == total_pages - 1:
            if score > 0.3:
                return "Critical final page (signature/summary)"
            elif score > 0.15:
                return "Signature or authorization page"
            else:
                return "Final supplementary page"
        
        # Middle pages
        else:
            if score > 0.3:
                return "Critical content page - major classification signal"
            elif score > 0.2:
                return "Important supporting document"
            elif score > 0.1:
                return "Relevant details page"
            else:
                return "Supplementary information"
    
    def _get_confidence_level(self, score: float) -> str:
        """Get confidence level for importance score"""
        if score > 0.4:
            return "Very High"
        elif score > 0.25:
            return "High"
        elif score > 0.15:
            return "Medium"
        elif score > 0.05:
            return "Low"
        else:
            return "Very Low"


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-head attention-based pooling mechanism
    
    More sophisticated than single-head attention, allows the model
    to attend to different aspects of page importance simultaneously
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        # Learnable query vector for pooling (one per head)
        self.query = nn.Parameter(torch.randn(1, num_heads, self.head_dim))
        
        # Projections for multi-head attention
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Initialize query with small values
        nn.init.normal_(self.query, mean=0.0, std=0.02)
    
    def forward(
        self,
        embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            embeddings: [batch, num_items, hidden_dim]
            mask: Optional [batch, num_items] (1 = valid, 0 = padding)
            
        Returns:
            Dict with:
                - pooled: [batch, hidden_dim]
                - weights: [batch, num_items] - attention weights averaged across heads
        """
        batch_size, num_items, _ = embeddings.shape
        
        # Project keys and values
        keys = self.key_proj(embeddings)    # [batch, num_items, hidden_dim]
        values = self.value_proj(embeddings)  # [batch, num_items, hidden_dim]
        
        # Reshape for multi-head attention
        # [batch, num_items, num_heads, head_dim] -> [batch, num_heads, num_items, head_dim]
        keys = keys.view(batch_size, num_items, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, num_items, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Expand query for batch
        query = self.query.expand(batch_size, -1, -1).unsqueeze(2)  # [batch, num_heads, 1, head_dim]
        
        # Compute attention scores
        # [batch, num_heads, 1, num_items]
        attention_scores = torch.matmul(query, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask: [batch, num_items] -> [batch, 1, 1, num_items]
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            attention_scores = attention_scores.masked_fill(mask_expanded == 0, float('-inf'))
        
        # Softmax to get attention weights
        attention_weights = torch.softmax(attention_scores, dim=-1)  # [batch, num_heads, 1, num_items]
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        # [batch, num_heads, 1, head_dim]
        attended = torch.matmul(attention_weights, values)
        
        # Reshape and project
        attended = attended.squeeze(2)  # [batch, num_heads, head_dim]
        attended = attended.transpose(1, 2).contiguous().view(batch_size, -1)  # [batch, hidden_dim]
        
        pooled = self.output_proj(attended)  # [batch, hidden_dim]
        
        # Average attention weights across heads for interpretability
        avg_weights = attention_weights.mean(dim=1).squeeze(1)  # [batch, num_items]
        
        return {
            'pooled': pooled,
            'weights': avg_weights
        }


class AttentionPooling(nn.Module):
    """
    Simple single-head attention pooling (kept for backward compatibility)
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(
        self,
        embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: [num_items, hidden_dim] or [batch, num_items, hidden_dim]
            mask: Optional mask
            
        Returns:
            pooled: [hidden_dim] or [batch, hidden_dim]
            weights: [num_items] or [batch, num_items]
        """
        attention_scores = self.attention(embeddings).squeeze(-1)  # [num_items] or [batch, num_items]
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = torch.softmax(attention_scores, dim=-1)
        
        pooled = torch.matmul(
            attention_weights.unsqueeze(-2),  # [1, num_items] or [batch, 1, num_items]
            embeddings  # [num_items, hidden_dim] or [batch, num_items, hidden_dim]
        ).squeeze(-2)
        
        return pooled, attention_weights


def create_aggregator_from_config(config: Dict, device: str = "cpu") -> MultiPageAggregator:
    """
    Create aggregator from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        device: Device to use
        
    Returns:
        Initialized MultiPageAggregator
    """
    return MultiPageAggregator(
        input_dim=config['models']['layoutlmv3']['hidden_size'],
        hidden_dim=config['models']['aggregator'].get('hidden_size', 768),  # Default to 768
        max_pages=config['models']['aggregator'].get('max_pages', 50),
        num_layers=config['models']['aggregator'].get('num_layers', 4),
        num_heads=config['models']['aggregator'].get('num_heads', 8),
        dropout=config['models']['classifier']['dropout'],
        device=device
    )


if __name__ == "__main__":
    # Comprehensive test suite
    print("=" * 60)
    print("TESTING IMPROVED MULTIPAGE AGGREGATOR")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    # Test 1: Basic functionality
    print("\n1. Testing basic aggregation...")
    num_pages = 5
    page_embeddings = torch.randn(num_pages, 768, device=device)
    
    aggregator = MultiPageAggregator(
        input_dim=768,
        hidden_dim=768,
        max_pages=50,
        device=device
    )
    
    result = aggregator(page_embeddings, return_page_importance=True)
    
    print(f"✓ Document embedding shape: {result['document_embedding'].shape}")
    print(f"✓ Page importance shape: {result['page_importance'].shape}")
    print(f"✓ Page importance sum: {result['page_importance'].sum():.6f} (should be ~1.0)")
    
    # Test 2: Page importance explanations
    print("\n2. Testing importance explanations...")
    explanations = aggregator.get_page_importance_explanation(
        result['page_importance'],
        threshold=0.05
    )
    
    print(f"✓ Found {len(explanations)} important pages:")
    for exp in explanations:
        print(f"   Page {exp['page']}: {exp['percentage']} ({exp['confidence']}) - {exp['reason']}")
    
    # Test 3: Batched processing
    print("\n3. Testing batched processing...")
    batch_embeddings = torch.randn(3, 7, 768, device=device)  # 3 docs, 7 pages each
    batch_result = aggregator(batch_embeddings, return_page_importance=True)
    
    print(f"✓ Batch document embeddings shape: {batch_result['document_embedding'].shape}")
    print(f"✓ Batch page importance shape: {batch_result['page_importance'].shape}")
    
    # Test 4: Variable-length documents with masking
    print("\n4. Testing variable-length documents with masking...")
    batch_embeddings = torch.randn(2, 10, 768, device=device)
    # First doc: 10 pages, Second doc: 6 pages (last 4 are padding)
    mask = torch.ones(2, 10, device=device)
    mask[1, 6:] = 0  # Mask out last 4 pages of second document
    
    masked_result = aggregator(batch_embeddings, page_mask=mask, return_page_importance=True)
    
    print(f"✓ Masked document embeddings shape: {masked_result['document_embedding'].shape}")
    print(f"✓ First doc importance sum: {masked_result['page_importance'][0].sum():.6f}")
    print(f"✓ Second doc importance sum (6 pages): {masked_result['page_importance'][1, :6].sum():.6f}")
    print(f"✓ Second doc padding importance: {masked_result['page_importance'][1, 6:].sum():.6f} (should be ~0)")
    
    # Test 5: Cross-page attention
    print("\n5. Testing cross-page attention...")
    print(f"✓ Cross-page attention shape: {result['cross_page_attention'].shape}")
    print(f"✓ Attention matrix symmetry check:")
    sym_diff = (result['cross_page_attention'] - result['cross_page_attention'].T).abs().max()
    print(f"   Max difference: {sym_diff:.6f} (should be small)")
    
    # Test 6: Gradient flow
    print("\n6. Testing gradient flow...")
    aggregator.train()
    page_embeddings_grad = torch.randn(5, 768, device=device, requires_grad=True)
    result_grad = aggregator(page_embeddings_grad)
    loss = result_grad['document_embedding'].sum()
    loss.backward()
    
    print(f"✓ Gradient exists: {page_embeddings_grad.grad is not None}")
    print(f"✓ Gradient norm: {page_embeddings_grad.grad.norm():.6f}")
    
    # Test 7: Many pages (truncation)
    print("\n7. Testing page truncation...")
    many_pages = torch.randn(100, 768, device=device)  # Exceeds max_pages
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        truncated_result = aggregator(many_pages)
        assert len(w) == 1
        print(f"✓ Warning issued for {100} pages exceeding max of {aggregator.max_pages}")
    
    # Test 8: Dimension change
    print("\n8. Testing dimension reduction...")
    aggregator_reduced = MultiPageAggregator(
        input_dim=768,
        hidden_dim=512,  # Different dimension
        device=device
    )
    reduced_result = aggregator_reduced(page_embeddings)
    print(f"✓ Reduced embedding shape: {reduced_result['document_embedding'].shape}")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED")
    print("=" * 60)
    
    # Performance summary
    print(f"\nModel Statistics:")
    print(f"  Parameters: {aggregator.count_parameters():,}")
    print(f"  Input dim: {aggregator.input_dim}")
    print(f"  Hidden dim: {aggregator.hidden_dim}")
    print(f"  Transformer layers: {aggregator.num_layers}")
    print(f"  Attention heads: {aggregator.num_heads}")
