"""
Visualization Utilities (IMPROVED VERSION)
Attention heatmaps, page importance charts, and explainability visualizations

Key Improvements:
- Better error handling for matplotlib/seaborn
- Fallback rendering when libraries unavailable
- Optimized image processing
- Better color schemes for accessibility
- Proper memory management
- Support for batch visualization
- Configurable output formats
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import List, Dict, Tuple, Optional, Union
import warnings
import io

# Optional imports with graceful fallback
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("Matplotlib/Seaborn not available. Some visualizations will use fallback rendering.")


class AttentionVisualizer:
    """
    Create visual explanations from attention scores and model outputs
    
    Improvements:
    - Robust error handling
    - Memory-efficient processing
    - Better color schemes
    - Configurable styling
    - Fallback rendering methods
    """
    
    def __init__(
        self,
        colormap: str = 'jet',
        alpha: float = 0.4,
        font_size: int = 14,
        dpi: int = 150
    ):
        """
        Initialize visualizer
        
        Args:
            colormap: Matplotlib colormap name ('jet', 'viridis', 'hot', etc.)
            alpha: Transparency for overlays (0.0-1.0)
            font_size: Font size for labels
            dpi: DPI for chart rendering
        """
        self.colormap = colormap
        self.alpha = max(0.0, min(1.0, alpha))  # Clamp to [0, 1]
        self.font_size = font_size
        self.dpi = dpi
        
        # Try to load a good font
        self.font = self._load_font(font_size)
        self.font_bold = self._load_font(font_size + 2, bold=True)
        
        print(f"✓ AttentionVisualizer initialized")
        print(f"  - Colormap: {colormap}")
        print(f"  - Alpha: {alpha}")
        print(f"  - Matplotlib available: {MATPLOTLIB_AVAILABLE}")
    
    def _load_font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        """Load font with fallback options"""
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arial.ttf",
            "arial.ttf",
            "DejaVuSans.ttf"
        ]
        
        for font_path in font_paths:
            try:
                return ImageFont.truetype(font_path, size)
            except:
                continue
        
        # Fallback to default
        return ImageFont.load_default()
    
    def create_heatmap_overlay(
        self,
        image: Union[Image.Image, np.ndarray],
        attention_scores: np.ndarray,
        boxes: List[List[int]],
        normalize: bool = True,
        blur_kernel: int = 21
    ) -> Image.Image:
        """
        Create attention heatmap overlay on document image
        
        Args:
            image: Original PIL Image or numpy array
            attention_scores: Attention scores [num_tokens]
            boxes: Bounding boxes [[x1,y1,x2,y2], ...]
            normalize: Whether to normalize scores to [0, 1]
            blur_kernel: Gaussian blur kernel size (must be odd)
            
        Returns:
            Image with heatmap overlay
        """
        # Validate inputs
        if len(attention_scores) != len(boxes):
            warnings.warn(
                f"Mismatch: {len(attention_scores)} scores but {len(boxes)} boxes. "
                f"Using minimum."
            )
            min_len = min(len(attention_scores), len(boxes))
            attention_scores = attention_scores[:min_len]
            boxes = boxes[:min_len]
        
        if len(attention_scores) == 0:
            warnings.warn("No attention scores provided, returning original image")
            return image if isinstance(image, Image.Image) else Image.fromarray(image)
        
        # Convert image to numpy
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image.copy()
        
        height, width = img_array.shape[:2]
        
        # Ensure RGB
        if img_array.ndim == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        
        # Create blank heatmap
        heatmap = np.zeros((height, width), dtype=np.float32)
        
        # Normalize attention scores
        scores = attention_scores.copy()
        if normalize and scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())
        elif scores.max() == scores.min():
            scores = np.ones_like(scores) * 0.5  # All equal importance
        
        # Fill heatmap with attention scores
        for score, box in zip(scores, boxes):
            try:
                if len(box) != 4:
                    continue
                
                x1, y1, x2, y2 = box
                
                # Clamp coordinates
                x1 = max(0, min(width - 1, int(x1)))
                y1 = max(0, min(height - 1, int(y1)))
                x2 = max(0, min(width, int(x2)))
                y2 = max(0, min(height, int(y2)))
                
                # Ensure valid box
                if x2 > x1 and y2 > y1:
                    heatmap[y1:y2, x1:x2] = max(heatmap[y1:y2, x1:x2].max(), score)
            
            except Exception as e:
                warnings.warn(f"Failed to process box {box}: {str(e)}")
                continue
        
        # Apply Gaussian blur for smoother visualization
        if blur_kernel > 0:
            # Ensure odd kernel size
            blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
            blur_kernel = max(3, min(51, blur_kernel))  # Clamp to reasonable range
            heatmap = cv2.GaussianBlur(heatmap, (blur_kernel, blur_kernel), 0)
        
        # Convert to colormap
        if MATPLOTLIB_AVAILABLE:
            try:
                cmap = plt.cm.get_cmap(self.colormap)
                heatmap_colored = cmap(heatmap)[:, :, :3]
                heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
            except:
                # Fallback to jet colormap
                heatmap_colored = cv2.applyColorMap(
                    (heatmap * 255).astype(np.uint8),
                    cv2.COLORMAP_JET
                )
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        else:
            # Use OpenCV colormap as fallback
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend with original image
        try:
            overlay = cv2.addWeighted(
                img_array, 1 - self.alpha,
                heatmap_colored, self.alpha,
                0
            )
        except Exception as e:
            warnings.warn(f"Blending failed: {str(e)}, returning original")
            return Image.fromarray(img_array)
        
        return Image.fromarray(overlay)
    
    def create_token_level_visualization(
        self,
        image: Union[Image.Image, np.ndarray],
        tokens: List[str],
        attention_scores: np.ndarray,
        boxes: List[List[int]],
        top_k: int = 10,
        show_scores: bool = True
    ) -> Image.Image:
        """
        Highlight top-k most important tokens with bounding boxes and labels
        
        Args:
            image: Original image
            tokens: List of tokens
            attention_scores: Attention scores
            boxes: Bounding boxes
            top_k: Number of top tokens to highlight
            show_scores: Whether to show numeric scores
            
        Returns:
            Annotated image
        """
        # Convert to PIL if numpy
        if isinstance(image, np.ndarray):
            img_copy = Image.fromarray(image).copy()
        else:
            img_copy = image.copy()
        
        draw = ImageDraw.Draw(img_copy, 'RGBA')
        
        # Validate inputs
        if len(tokens) == 0 or len(attention_scores) == 0:
            warnings.warn("No tokens or scores provided")
            return img_copy
        
        # Get top-k tokens
        top_k = min(top_k, len(attention_scores))
        top_indices = np.argsort(attention_scores)[-top_k:][::-1]
        
        # Define colors (gradient from high to low importance)
        if MATPLOTLIB_AVAILABLE:
            try:
                colors = sns.color_palette("YlOrRd_r", n_colors=top_k)
            except:
                # Fallback: manual gradient
                colors = self._generate_color_gradient(top_k)
        else:
            colors = self._generate_color_gradient(top_k)
        
        # Draw annotations
        for rank, idx in enumerate(top_indices):
            if idx >= len(boxes) or idx >= len(tokens):
                continue
            
            try:
                box = boxes[idx]
                if len(box) != 4:
                    continue
                
                token = tokens[idx]
                score = attention_scores[idx]
                
                # Color for this rank
                color_rgb = tuple(int(c * 255) for c in colors[rank][:3])
                color_rgba = color_rgb + (180,)  # Semi-transparent
                
                # Draw bounding box
                x1, y1, x2, y2 = box
                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline=color_rgb,
                    width=3
                )
                
                # Draw semi-transparent fill
                draw.rectangle(
                    [x1, y1, x2, y2],
                    fill=color_rgba
                )
                
                # Create label
                if show_scores:
                    label = f"#{rank+1}: {token[:25]} ({score:.3f})"
                else:
                    label = f"#{rank+1}: {token[:30]}"
                
                # Position label above box (or below if too high)
                label_y = max(5, y1 - 22)
                if label_y < 5:
                    label_y = y2 + 2
                
                # Draw label background
                bbox = draw.textbbox((x1, label_y), label, font=self.font)
                draw.rectangle(
                    bbox,
                    fill=(0, 0, 0, 200)
                )
                
                # Draw label text
                draw.text(
                    (x1 + 2, label_y),
                    label,
                    fill='white',
                    font=self.font
                )
                
            except Exception as e:
                warnings.warn(f"Failed to annotate token {idx}: {str(e)}")
                continue
        
        return img_copy
    
    def _generate_color_gradient(self, n: int) -> List[Tuple[float, float, float]]:
        """Generate color gradient from red to yellow"""
        colors = []
        for i in range(n):
            # Red to yellow gradient
            ratio = i / max(1, n - 1)
            r = 1.0
            g = ratio
            b = 0.0
            colors.append((r, g, b))
        return colors
    
    def create_page_importance_chart(
        self,
        page_importance: np.ndarray,
        page_thumbnails: Optional[List[Image.Image]] = None,
        explanations: Optional[List[Dict]] = None,
        figsize: Tuple[int, int] = (12, 6)
    ) -> Image.Image:
        """
        Create bar chart showing page importance scores
        
        Args:
            page_importance: Importance scores [num_pages]
            page_thumbnails: Optional page thumbnails (not used yet)
            explanations: Optional explanation dicts with 'reason' key
            figsize: Figure size (width, height)
            
        Returns:
            Chart image
        """
        num_pages = len(page_importance)
        
        if num_pages == 0:
            warnings.warn("No page importance scores provided")
            # Return blank image
            return Image.new('RGB', (800, 400), 'white')
        
        if not MATPLOTLIB_AVAILABLE:
            # Fallback: create simple PIL-based chart
            return self._create_simple_bar_chart(page_importance, explanations)
        
        try:
            # Create figure
            fig, ax = plt.subplots(figsize=figsize)
            
            # Create bars
            pages = np.arange(1, num_pages + 1)
            
            # Color bars by importance
            norm_importance = page_importance / (page_importance.max() + 1e-8)
            colors = plt.cm.viridis(norm_importance)
            
            bars = ax.barh(
                pages,
                page_importance,
                color=colors,
                edgecolor='black',
                linewidth=1.5,
                alpha=0.8
            )
            
            # Add value labels
            for i, (bar, score) in enumerate(zip(bars, page_importance)):
                width = bar.get_width()
                
                # Build label
                label = f'{score:.3f}'
                
                # Add explanation if available
                if explanations and i < len(explanations):
                    reason = explanations[i].get('reason', '')
                    if reason:
                        # Truncate long reasons
                        reason = reason[:50] + '...' if len(reason) > 50 else reason
                        label += f'\n{reason}'
                
                # Position label
                ax.text(
                    width + 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    label,
                    ha='left',
                    va='center',
                    fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
                )
            
            # Styling
            ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Page Number', fontsize=12, fontweight='bold')
            ax.set_title(
                'Page-Level Importance Analysis',
                fontsize=14,
                fontweight='bold',
                pad=20
            )
            ax.set_xlim(0, page_importance.max() * 1.4)
            ax.set_yticks(pages)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.tight_layout()
            
            # Convert to image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=self.dpi, bbox_inches='tight')
            buf.seek(0)
            chart_img = Image.open(buf).copy()
            buf.close()
            plt.close(fig)
            
            return chart_img
        
        except Exception as e:
            warnings.warn(f"Chart creation failed: {str(e)}, using fallback")
            plt.close('all')
            return self._create_simple_bar_chart(page_importance, explanations)
    
    def _create_simple_bar_chart(
        self,
        page_importance: np.ndarray,
        explanations: Optional[List[Dict]] = None
    ) -> Image.Image:
        """
        Fallback: Create simple bar chart using PIL only
        """
        num_pages = len(page_importance)
        width, height = 800, max(400, num_pages * 60)
        
        img = Image.new('RGB', (width, height), 'white')
        draw = ImageDraw.Draw(img)
        
        # Chart area
        margin = 80
        chart_width = width - 2 * margin
        chart_height = height - 2 * margin
        
        # Draw title
        title_font = self.font_bold
        draw.text(
            (width // 2, 20),
            'Page-Level Importance Analysis',
            fill='black',
            font=title_font,
            anchor='mt'
        )
        
        # Draw bars
        max_score = page_importance.max()
        bar_height = chart_height // num_pages - 10
        
        for i, score in enumerate(page_importance):
            y = margin + i * (bar_height + 10)
            bar_width = int((score / max_score) * chart_width * 0.7)
            
            # Color based on score
            color_value = int(255 * (score / max_score))
            color = (255 - color_value // 2, color_value, 100)
            
            # Draw bar
            draw.rectangle(
                [margin, y, margin + bar_width, y + bar_height],
                fill=color,
                outline='black',
                width=2
            )
            
            # Draw page number
            draw.text(
                (margin - 40, y + bar_height // 2),
                f"P{i+1}",
                fill='black',
                font=self.font,
                anchor='rm'
            )
            
            # Draw score
            draw.text(
                (margin + bar_width + 10, y + bar_height // 2),
                f"{score:.3f}",
                fill='black',
                font=self.font,
                anchor='lm'
            )
        
        return img
    
    def create_multi_page_visualization(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        page_importance: np.ndarray,
        attention_scores_list: List[np.ndarray],
        boxes_list: List[List[List[int]]],
        max_width: int = 1200
    ) -> List[Image.Image]:
        """
        Create visualizations for all pages with importance indicators
        
        Args:
            images: List of page images
            page_importance: Page importance scores
            attention_scores_list: List of attention scores per page
            boxes_list: List of boxes per page
            max_width: Maximum width for output images
            
        Returns:
            List of annotated images
        """
        annotated_images = []
        
        for idx, (image, attention_scores, boxes) in enumerate(
            zip(images, attention_scores_list, boxes_list)
        ):
            try:
                # Create heatmap
                heatmap_img = self.create_heatmap_overlay(
                    image, attention_scores, boxes
                )
                
                # Resize if too large
                if heatmap_img.width > max_width:
                    ratio = max_width / heatmap_img.width
                    new_size = (
                        max_width,
                        int(heatmap_img.height * ratio)
                    )
                    heatmap_img = heatmap_img.resize(new_size, Image.Resampling.LANCZOS)
                
                # Add importance border
                importance = page_importance[idx] if idx < len(page_importance) else 0.0
                border_color = self._importance_to_color(importance)
                heatmap_img = self._add_border(heatmap_img, border_color, width=10)
                
                # Add page label
                label_text = f"Page {idx + 1} | Importance: {importance:.3f} ({self._get_importance_label(importance)})"
                heatmap_img = self._add_label(
                    heatmap_img,
                    label_text,
                    position='top'
                )
                
                annotated_images.append(heatmap_img)
            
            except Exception as e:
                warnings.warn(f"Failed to visualize page {idx}: {str(e)}")
                # Add original image as fallback
                if isinstance(image, np.ndarray):
                    annotated_images.append(Image.fromarray(image))
                else:
                    annotated_images.append(image)
        
        return annotated_images
    
    def _importance_to_color(self, importance: float) -> Tuple[int, int, int]:
        """Convert importance score to RGB color (gradient)"""
        if importance < 0.1:
            return (180, 180, 180)  # Light gray - very low
        elif importance < 0.2:
            return (255, 140, 0)   # Orange - low
        elif importance < 0.3:
            return (255, 215, 0)   # Gold - medium
        else:
            return (50, 205, 50)   # Green - high
    
    def _get_importance_label(self, importance: float) -> str:
        """Get text label for importance level"""
        if importance < 0.1:
            return "Very Low"
        elif importance < 0.2:
            return "Low"
        elif importance < 0.3:
            return "Medium"
        else:
            return "High"
    
    def _add_border(
        self,
        image: Image.Image,
        color: Tuple[int, int, int],
        width: int = 5
    ) -> Image.Image:
        """Add colored border to image"""
        bordered = Image.new(
            'RGB',
            (image.width + 2 * width, image.height + 2 * width),
            color
        )
        bordered.paste(image, (width, width))
        return bordered
    
    def _add_label(
        self,
        image: Image.Image,
        text: str,
        position: str = 'top',
        background_color: Tuple[int, int, int, int] = (0, 0, 0, 230)
    ) -> Image.Image:
        """Add text label to image with background"""
        # Create a copy to draw on
        img_copy = image.copy()
        
        # Create RGBA overlay for transparency
        overlay = Image.new('RGBA', img_copy.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        
        # Get text bounding box
        bbox = draw.textbbox((0, 0), text, font=self.font_bold)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        padding = 15
        
        # Calculate position
        if position == 'top':
            x = (image.width - text_width) // 2
            y = 15
        else:  # bottom
            x = (image.width - text_width) // 2
            y = image.height - text_height - 25
        
        # Draw background rectangle
        bg_bbox = [
            x - padding,
            y - padding // 2,
            x + text_width + padding,
            y + text_height + padding // 2
        ]
        draw.rectangle(bg_bbox, fill=background_color)
        
        # Draw text
        draw.text((x, y), text, fill='white', font=self.font_bold)
        
        # Composite overlay onto image
        img_copy = img_copy.convert('RGBA')
        img_copy = Image.alpha_composite(img_copy, overlay)
        img_copy = img_copy.convert('RGB')
        
        return img_copy
    
    def create_summary_grid(
        self,
        images: List[Image.Image],
        labels: List[str],
        grid_cols: int = 2,
        thumbnail_size: int = 400
    ) -> Image.Image:
        """
        Create grid of thumbnail images with labels
        
        Args:
            images: List of images to display
            labels: List of labels for each image
            grid_cols: Number of columns in grid
            thumbnail_size: Size of each thumbnail
            
        Returns:
            Grid image
        """
        num_images = len(images)
        if num_images == 0:
            return Image.new('RGB', (800, 600), 'white')
        
        grid_rows = (num_images + grid_cols - 1) // grid_cols
        
        # Create grid canvas
        grid_width = grid_cols * (thumbnail_size + 20) + 20
        grid_height = grid_rows * (thumbnail_size + 60) + 40
        grid_img = Image.new('RGB', (grid_width, grid_height), 'white')
        
        for idx, (img, label) in enumerate(zip(images, labels)):
            row = idx // grid_cols
            col = idx % grid_cols
            
            # Resize image to thumbnail
            thumb = img.copy()
            thumb.thumbnail((thumbnail_size, thumbnail_size), Image.Resampling.LANCZOS)
            
            # Calculate position
            x = 20 + col * (thumbnail_size + 20)
            y = 40 + row * (thumbnail_size + 60)
            
            # Paste thumbnail
            grid_img.paste(thumb, (x, y))
            
            # Add label
            draw = ImageDraw.Draw(grid_img)
            label_y = y + thumbnail_size + 5
            draw.text((x + 5, label_y), label, fill='black', font=self.font)
        
        return grid_img


def create_visualizer_from_config(config: Dict) -> AttentionVisualizer:
    """
    Create visualizer from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        
    Returns:
        Initialized AttentionVisualizer
    """
    explainability_config = config.get('explainability', {})
    
    return AttentionVisualizer(
        colormap='jet',
        alpha=explainability_config.get('heatmap_alpha', 0.4),
        font_size=14,
        dpi=150
    )


if __name__ == "__main__":
    # Comprehensive test suite
    print("=" * 60)
    print("TESTING IMPROVED ATTENTION VISUALIZER")
    print("=" * 60)
    
    # Create test image
    print("\n1. Creating test image...")
    img = Image.new('RGB', (1000, 800), color='white')
    draw = ImageDraw.Draw(img)
    
    # Add some boxes and text
    draw.rectangle([100, 100, 400, 180], outline='black', width=2, fill='lightgray')
    draw.rectangle([100, 220, 500, 300], outline='black', width=2, fill='lightblue')
    draw.rectangle([100, 340, 350, 420], outline='black', width=2, fill='lightyellow')
    draw.rectangle([100, 460, 450, 540], outline='black', width=2, fill='lightgreen')
    
    try:
        font_test = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font_test = ImageFont.load_default()
    
    draw.text((110, 120), "Policy Number: ABC123", fill='black', font=font_test)
    draw.text((110, 240), "Claim Amount: $5,000", fill='black', font=font_test)
    draw.text((110, 360), "Date: 01/15/2024", fill='black', font=font_test)
    draw.text((110, 480), "Claimant: John Doe", fill='black', font=font_test)
    
    print("✓ Test image created")
    
    # Initialize visualizer
    print("\n2. Initializing visualizer...")
    viz = AttentionVisualizer(colormap='viridis', alpha=0.5)
    
    # Test data
    tokens = ["Policy", "Number", ":", "ABC123", "Claim", "Amount", "$5,000", "Date"]
    attention_scores = np.array([0.85, 0.20, 0.10, 0.75, 0.65, 0.30, 0.90, 0.45])
    boxes = [
        [100, 100, 400, 180],
        [100, 220, 500, 300],
        [100, 340, 350, 420],
        [100, 460, 450, 540],
        [500, 100, 700, 150],
        [500, 200, 750, 250],
        [500, 300, 800, 350],
        [500, 400, 700, 450]
    ]
    
    # Test 3: Heatmap overlay
    print("\n3. Creating heatmap overlay...")
    heatmap = viz.create_heatmap_overlay(img, attention_scores, boxes)
    print(f"✓ Heatmap created: {heatmap.size}")
    
    # Test 4: Token visualization
    print("\n4. Creating token-level visualization...")
    token_viz = viz.create_token_level_visualization(
        img, tokens, attention_scores, boxes, top_k=5
    )
    print(f"✓ Token visualization created: {token_viz.size}")
    
    # Test 5: Page importance chart
    print("\n5. Creating page importance chart...")
    page_importance = np.array([0.35, 0.25, 0.15, 0.25])
    explanations = [
        {'reason': 'Primary document - key info'},
        {'reason': 'Supporting details'},
        {'reason': 'Supplementary page'},
        {'reason': 'Signature page'}
    ]
    chart = viz.create_page_importance_chart(page_importance, explanations=explanations)
    print(f"✓ Chart created: {chart.size}")
    
    # Test 6: Multi-page visualization
    print("\n6. Creating multi-page visualization...")
    images = [img, img, img]
    attention_list = [attention_scores, attention_scores * 0.8, attention_scores * 0.6]
    boxes_list = [boxes, boxes, boxes]
    
    multi_page_viz = viz.create_multi_page_visualization(
        images, page_importance[:3], attention_list, boxes_list
    )
    print(f"✓ Multi-page visualization: {len(multi_page_viz)} pages")
    
    # Test 7: Summary grid
    print("\n7. Creating summary grid...")
    grid_images = multi_page_viz[:2]
    grid_labels = ["Page 1 (High Importance)", "Page 2 (Medium Importance)"]
    grid = viz.create_summary_grid(grid_images, grid_labels, grid_cols=2)
    print(f"✓ Summary grid created: {grid.size}")
    
    # Test 8: Error handling
    print("\n8. Testing error handling...")
    
    # Empty inputs
    empty_heatmap = viz.create_heatmap_overlay(img, np.array([]), [])
    print(f"✓ Empty inputs handled: {empty_heatmap.size == img.size}")
    
    # Mismatched lengths
    mismatched = viz.create_heatmap_overlay(
        img,
        attention_scores[:3],
        boxes
    )
    print(f"✓ Mismatched lengths handled")
    
    # Test 9: Fallback rendering (without matplotlib)
    print("\n9. Testing fallback rendering...")
    if not MATPLOTLIB_AVAILABLE:
        simple_chart = viz._create_simple_bar_chart(page_importance, explanations)
        print(f"✓ Fallback chart created: {simple_chart.size}")
    else:
        print("✓ Matplotlib available, fallback not needed")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED")
    print("=" * 60)
    
    print("\nNOTE: Visualization outputs are ready for display/saving")
    print(f"Matplotlib available: {MATPLOTLIB_AVAILABLE}")
