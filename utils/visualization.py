"""
Visualization Utilities
Attention heatmaps, page importance charts, and GradCAM
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import List, Dict, Tuple
import io


class AttentionVisualizer:
    """
    Create visual explanations from attention scores
    """
    
    def __init__(self, colormap: str = 'jet', alpha: float = 0.4):
        self.colormap = colormap
        self.alpha = alpha
    
    def create_heatmap_overlay(
        self,
        image: Image.Image,
        attention_scores: np.ndarray,
        boxes: List[List[int]],
        normalize: bool = True
    ) -> Image.Image:
        """
        Create attention heatmap overlay on document image
        
        Args:
            image: Original PIL Image
            attention_scores: Attention scores [num_tokens]
            boxes: Bounding boxes [[x1,y1,x2,y2], ...]
            normalize: Whether to normalize scores
            
        Returns:
            Image with heatmap overlay
        """
        # Convert image to numpy
        img_array = np.array(image)
        height, width = img_array.shape[:2]
        
        # Create blank heatmap
        heatmap = np.zeros((height, width), dtype=np.float32)
        
        # Normalize attention scores
        if normalize:
            attention_scores = (attention_scores - attention_scores.min()) / \
                             (attention_scores.max() - attention_scores.min() + 1e-8)
        
        # Fill heatmap with attention scores
        for score, box in zip(attention_scores, boxes):
            if len(box) == 4:
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                heatmap[y1:y2, x1:x2] = score
        
        # Apply Gaussian blur for smoother visualization
        heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
        
        # Convert to colormap
        heatmap_colored = plt.cm.get_cmap(self.colormap)(heatmap)
        heatmap_colored = (heatmap_colored[:, :, :3] * 255).astype(np.uint8)
        
        # Blend with original image
        overlay = cv2.addWeighted(
            img_array, 1 - self.alpha,
            heatmap_colored, self.alpha,
            0
        )
        
        return Image.fromarray(overlay)
    
    def create_token_level_visualization(
        self,
        image: Image.Image,
        tokens: List[str],
        attention_scores: np.ndarray,
        boxes: List[List[int]],
        top_k: int = 10
    ) -> Image.Image:
        """
        Highlight top-k most important tokens with boxes and labels
        
        Args:
            image: Original image
            tokens: List of tokens
            attention_scores: Attention scores
            boxes: Bounding boxes
            top_k: Number of top tokens to highlight
            
        Returns:
            Annotated image
        """
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy)
        
        # Get top-k tokens
        top_indices = np.argsort(attention_scores)[-top_k:][::-1]
        
        # Define colors (red to yellow gradient)
        colors = sns.color_palette("YlOrRd", n_colors=top_k)
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except:
            font = ImageFont.load_default()
        
        for rank, idx in enumerate(top_indices):
            if idx < len(boxes) and idx < len(tokens):
                box = boxes[idx]
                token = tokens[idx]
                score = attention_scores[idx]
                
                # Draw bounding box
                color = tuple(int(c * 255) for c in colors[rank])
                draw.rectangle(box, outline=color, width=3)
                
                # Draw label
                label = f"{token[:20]} ({score:.3f})"
                label_pos = (box[0], max(0, box[1] - 20))
                draw.rectangle(
                    [label_pos[0], label_pos[1], label_pos[0] + 200, label_pos[1] + 18],
                    fill=color
                )
                draw.text(label_pos, label, fill='white', font=font)
        
        return img_copy
    
    def create_page_importance_chart(
        self,
        page_importance: np.ndarray,
        page_thumbnails: List[Image.Image] = None,
        explanations: List[Dict] = None
    ) -> Image.Image:
        """
        Create bar chart showing page importance scores
        
        Args:
            page_importance: Importance scores [num_pages]
            page_thumbnails: Optional page thumbnails
            explanations: Optional explanation dicts
            
        Returns:
            Chart image
        """
        num_pages = len(page_importance)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create bars
        pages = np.arange(1, num_pages + 1)
        colors = plt.cm.viridis(page_importance / page_importance.max())
        
        bars = ax.barh(pages, page_importance, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, page_importance)):
            width = bar.get_width()
            label = f'{score:.3f}'
            
            if explanations and i < len(explanations):
                reason = explanations[i].get('reason', '')
                label += f'\n{reason}'
            
            ax.text(
                width + 0.01, bar.get_y() + bar.get_height() / 2,
                label, ha='left', va='center', fontsize=10
            )
        
        ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Page Number', fontsize=12, fontweight='bold')
        ax.set_title('Page-Level Importance Analysis', fontsize=14, fontweight='bold')
        ax.set_xlim(0, page_importance.max() * 1.3)
        ax.set_yticks(pages)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        # Convert to image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        chart_img = Image.open(buf)
        plt.close()
        
        return chart_img
    
    def create_multi_page_visualization(
        self,
        images: List[Image.Image],
        page_importance: np.ndarray,
        attention_scores_list: List[np.ndarray],
        boxes_list: List[List[List[int]]]
    ) -> List[Image.Image]:
        """
        Create visualizations for all pages
        
        Args:
            images: List of page images
            page_importance: Page importance scores
            attention_scores_list: List of attention scores per page
            boxes_list: List of boxes per page
            
        Returns:
            List of annotated images
        """
        annotated_images = []
        
        for idx, (image, attention_scores, boxes) in enumerate(
            zip(images, attention_scores_list, boxes_list)
        ):
            # Create heatmap
            heatmap_img = self.create_heatmap_overlay(
                image, attention_scores, boxes
            )
            
            # Add page importance border
            importance = page_importance[idx]
            border_color = self._importance_to_color(importance)
            heatmap_img = self._add_border(heatmap_img, border_color, width=10)
            
            # Add page number label
            heatmap_img = self._add_label(
                heatmap_img,
                f"Page {idx + 1} | Importance: {importance:.3f}",
                position='top'
            )
            
            annotated_images.append(heatmap_img)
        
        return annotated_images
    
    def _importance_to_color(self, importance: float) -> Tuple[int, int, int]:
        """Convert importance score to RGB color"""
        # Red (low) to Green (high) gradient
        if importance < 0.2:
            return (200, 200, 200)  # Gray
        elif importance < 0.3:
            return (255, 200, 0)  # Orange
        else:
            return (50, 200, 50)  # Green
    
    def _add_border(
        self,
        image: Image.Image,
        color: Tuple[int, int, int],
        width: int = 5
    ) -> Image.Image:
        """Add colored border to image"""
        bordered = Image.new('RGB', 
                            (image.width + 2*width, image.height + 2*width),
                            color)
        bordered.paste(image, (width, width))
        return bordered
    
    def _add_label(
        self,
        image: Image.Image,
        text: str,
        position: str = 'top'
    ) -> Image.Image:
        """Add text label to image"""
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Calculate text size (approximate)
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # Position
        if position == 'top':
            x = (image.width - text_width) // 2
            y = 20
        else:
            x = (image.width - text_width) // 2
            y = image.height - text_height - 20
        
        # Draw background rectangle
        padding = 10
        draw.rectangle(
            [x - padding, y - padding, x + text_width + padding, y + text_height + padding],
            fill=(0, 0, 0, 180)
        )
        
        # Draw text
        draw.text((x, y), text, fill='white', font=font)
        
        return image


if __name__ == "__main__":
    # Test visualization
    from PIL import Image, ImageDraw
    
    # Create test image
    img = Image.new('RGB', (800, 600), color='white')
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 300, 150], outline='black', width=2)
    draw.rectangle([100, 200, 400, 250], outline='black', width=2)
    draw.text((110, 110), "Policy Number", fill='black')
    draw.text((110, 210), "Claim Amount", fill='black')
    
    # Create dummy attention scores and boxes
    attention_scores = np.array([0.8, 0.6, 0.3, 0.4])
    boxes = [[100, 100, 300, 150], [100, 200, 400, 250], 
             [100, 300, 350, 350], [100, 400, 300, 450]]
    
    # Initialize visualizer
    viz = AttentionVisualizer()
    
    # Create heatmap
    heatmap = viz.create_heatmap_overlay(img, attention_scores, boxes)
    print(f"Heatmap created: {heatmap.size}")
    
    # Create page importance chart
    page_importance = np.array([0.35, 0.25, 0.15, 0.25])
    chart = viz.create_page_importance_chart(page_importance)
    print(f"Chart created: {chart.size}")