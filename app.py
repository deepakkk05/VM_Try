"""
Insurance Document Classifier - Gradio Application (IMPROVED VERSION)
Streamlit/Gradio Deployment with Robust Error Handling

CRITICAL IMPROVEMENTS:
- Loads trained model checkpoint (fixes untrained weights issue)
- Comprehensive error handling at every step
- OCR validation before classification
- Memory-efficient processing
- Better user feedback
- Graceful degradation when components fail
"""

import gradio as gr
import torch
import yaml
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import traceback
import warnings
from typing import Dict, List, Optional, Tuple, Any

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.document_classifier import create_classifier_from_config
from utils.preprocessing import DocumentPreprocessor
from utils.ocr import DocumentOCR
from utils.visualization import AttentionVisualizer


class InsuranceDocumentApp:
    """
    Main application class with production-ready error handling
    
    CRITICAL FIXES:
    - Loads model checkpoint before inference
    - Validates OCR results before passing to model
    - Handles all edge cases gracefully
    - Provides detailed error messages
    """
    
    def __init__(
        self,
        config_path: str = "config.yaml",
        checkpoint_path: Optional[str] = None
    ):
        """
        Initialize application
        
        Args:
            config_path: Path to configuration file
            checkpoint_path: Path to trained model checkpoint (CRITICAL!)
        """
        print("=" * 60)
        print("Insurance Document Classifier - Initializing...")
        print("=" * 60)
        
        try:
            # Load configuration
            print("\n1. Loading configuration...")
            if not Path(config_path).exists():
                raise FileNotFoundError(f"Config file not found: {config_path}")
            
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            print(f"✓ Configuration loaded from {config_path}")
            
            # Determine device
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"\n2. Device: {self.device}")
            if self.device == "cuda":
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
            
            # Initialize classifier
            print("\n3. Initializing classifier...")
            self.classifier = create_classifier_from_config(self.config, self.device)
            
            # CRITICAL: Load trained weights
            if checkpoint_path:
                print(f"\n4. Loading trained model checkpoint...")
                if not Path(checkpoint_path).exists():
                    warnings.warn(f"Checkpoint not found: {checkpoint_path}. Using untrained model!")
                    print("⚠️  WARNING: Model is UNTRAINED. Predictions will be random!")
                else:
                    self.classifier.load_checkpoint(checkpoint_path)
                    print(f"✓ Model checkpoint loaded successfully")
            else:
                warnings.warn("No checkpoint provided. Model is UNTRAINED!")
                print("⚠️  WARNING: Model is UNTRAINED. Predictions will be random!")
            
            # Set to evaluation mode
            self.classifier.eval()
            
            # Initialize preprocessor
            print("\n5. Initializing preprocessor...")
            self.preprocessor = DocumentPreprocessor(
                dpi=self.config['preprocessing'].get('pdf_dpi', 300),
                max_pages=self.config['preprocessing'].get('max_pages', 20),
                enhance=self.config['preprocessing'].get('enhance', False),  # Disabled by default
                enhancement_level=self.config['preprocessing'].get('enhancement_level', 'light')
            )
            print("✓ Preprocessor initialized")
            
            # Initialize OCR
            print("\n6. Initializing OCR...")
            self.ocr = DocumentOCR(
                lang=self.config['ocr'].get('lang', 'en'),
                use_angle_cls=self.config['ocr'].get('use_angle_cls', True),
                use_gpu=(self.device == "cuda"),
                show_log=False
            )
            print("✓ OCR initialized")
            
            # Initialize visualizer
            print("\n7. Initializing visualizer...")
            self.visualizer = AttentionVisualizer(
                alpha=self.config['explainability'].get('heatmap_alpha', 0.4),
                colormap='viridis',
                font_size=14
            )
            print("✓ Visualizer initialized")
            
            self.is_ready = True
            print("\n" + "=" * 60)
            print("✓ Application initialized successfully")
            print("=" * 60 + "\n")
            
        except Exception as e:
            self.is_ready = False
            print(f"\n❌ Initialization failed: {str(e)}")
            traceback.print_exc()
            raise RuntimeError(f"Failed to initialize application: {str(e)}")
    
    def process_document(
        self,
        file,
        return_visualizations: bool = True
    ) -> Dict[str, Any]:
        """
        Process uploaded document with comprehensive error handling
        
        Args:
            file: Uploaded file path or object
            return_visualizations: Whether to generate visualizations
            
        Returns:
            Dictionary with classification results and visualizations
        """
        if not self.is_ready:
            return self._create_error_response("Application not properly initialized")
        
        try:
            # Step 1: Load and preprocess document
            print("\n" + "=" * 60)
            print("PROCESSING DOCUMENT")
            print("=" * 60)
            
            images = self._load_document(file)
            if not images:
                return self._create_error_response(
                    "Failed to load document. Supported formats: PDF, PNG, JPG, JPEG"
                )
            
            print(f"\n✓ Loaded {len(images)} page(s)")
            
            # Step 2: Extract text with OCR
            print("\n" + "-" * 60)
            print("RUNNING OCR")
            print("-" * 60)
            
            words_list, boxes_list = self._extract_text(images)
            
            # CRITICAL: Validate OCR results
            if not self._validate_ocr_results(words_list, boxes_list):
                return self._create_error_response(
                    "OCR failed to extract text from document. "
                    "Please ensure the document contains readable text."
                )
            
            print(f"✓ Extracted text from {len(words_list)} pages")
            for i, words in enumerate(words_list):
                print(f"  Page {i+1}: {len(words)} words")
            
            # Step 3: Classify document
            print("\n" + "-" * 60)
            print("CLASSIFYING DOCUMENT")
            print("-" * 60)
            
            result = self._classify_document(
                images,
                words_list,
                boxes_list,
                return_visualizations
            )
            
            if result is None:
                return self._create_error_response(
                    "Classification failed. Please try a different document."
                )
            
            print(f"\n✓ Classification complete:")
            print(f"  Predicted: {result['predicted_class']}")
            print(f"  Confidence: {result['confidence']:.1%}")
            
            # Step 4: Generate visualizations
            visualizations = {}
            if return_visualizations:
                print("\n" + "-" * 60)
                print("GENERATING VISUALIZATIONS")
                print("-" * 60)
                
                visualizations = self._create_visualizations(
                    result,
                    images,
                    words_list,
                    boxes_list
                )
                print(f"✓ Generated {len(visualizations)} visualizations")
            
            # Step 5: Format response
            return self._format_response(result, visualizations, images)
        
        except Exception as e:
            print(f"\n❌ Error processing document: {str(e)}")
            traceback.print_exc()
            return self._create_error_response(
                f"Processing error: {str(e)}. Please try again or contact support."
            )
    
    def _load_document(self, file) -> List[Image.Image]:
        """Load document from file with error handling"""
        try:
            # Get file path
            if hasattr(file, 'name'):
                file_path = file.name
            elif isinstance(file, str):
                file_path = file
            else:
                warnings.warn(f"Unknown file type: {type(file)}")
                return []
            
            print(f"Loading: {file_path}")
            
            # Check file exists
            if not Path(file_path).exists():
                warnings.warn(f"File not found: {file_path}")
                return []
            
            # Determine file type
            file_ext = Path(file_path).suffix.lower()
            
            # Process based on type
            if file_ext == '.pdf':
                images = self.preprocessor.process_pdf(file_path)
            elif file_ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                img = self.preprocessor.process_image(file_path)
                images = [img] if img else []
            else:
                warnings.warn(f"Unsupported file format: {file_ext}")
                return []
            
            return images
        
        except Exception as e:
            warnings.warn(f"Failed to load document: {str(e)}")
            return []
    
    def _extract_text(
        self,
        images: List[Image.Image]
    ) -> Tuple[List[List[str]], List[List[List[int]]]]:
        """Extract text from images with validation"""
        try:
            # Run OCR on all pages
            ocr_results = self.ocr.batch_extract(
                images,
                min_confidence=0.5,
                show_progress=True
            )
            
            words_list = [result[0] for result in ocr_results]
            boxes_list = [result[1] for result in ocr_results]
            
            return words_list, boxes_list
        
        except Exception as e:
            warnings.warn(f"OCR extraction failed: {str(e)}")
            return [], []
    
    def _validate_ocr_results(
        self,
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]]
    ) -> bool:
        """
        Validate OCR results before classification
        
        CRITICAL: This prevents the "empty OCR results" error
        """
        if not words_list or not boxes_list:
            print("❌ OCR returned empty results")
            return False
        
        if len(words_list) != len(boxes_list):
            print(f"❌ OCR mismatch: {len(words_list)} word lists, {len(boxes_list)} box lists")
            return False
        
        # Check each page has text
        for i, (words, boxes) in enumerate(zip(words_list, boxes_list)):
            if not words or not boxes:
                print(f"❌ Page {i+1} has no text extracted")
                return False
            
            if len(words) != len(boxes):
                print(f"❌ Page {i+1}: {len(words)} words but {len(boxes)} boxes")
                return False
        
        return True
    
    def _classify_document(
        self,
        images: List[Image.Image],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        return_explainability: bool
    ) -> Optional[Dict]:
        """Classify document with error handling"""
        try:
            # Normalize boxes for LayoutLMv3
            normalized_boxes_list = []
            for boxes, image in zip(boxes_list, images):
                normalized = self.preprocessor.normalize_boxes(
                    boxes, image.width, image.height, scale=1000
                )
                normalized_boxes_list.append(normalized)
            
            # Run classification
            result = self.classifier.predict(
                images,
                words_list,
                normalized_boxes_list,
                return_explainability=return_explainability
            )
            
            return result
        
        except Exception as e:
            warnings.warn(f"Classification failed: {str(e)}")
            traceback.print_exc()
            return None
    
    def _create_visualizations(
        self,
        result: Dict,
        images: List[Image.Image],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]]
    ) -> Dict[str, Any]:
        """Create visualizations with error handling"""
        visualizations = {}
        
        try:
            # Attention heatmaps
            if 'token_attentions' in result and result['token_attentions']:
                heatmaps = []
                for idx, token_attn in enumerate(result['token_attentions']):
                    if idx < len(images) and idx < len(boxes_list):
                        try:
                            attention_scores = token_attn.get('attention_scores', np.array([]))
                            if len(attention_scores) > 0:
                                heatmap = self.visualizer.create_heatmap_overlay(
                                    images[idx],
                                    attention_scores,
                                    boxes_list[idx]
                                )
                                heatmaps.append(heatmap)
                        except Exception as e:
                            warnings.warn(f"Failed to create heatmap for page {idx}: {str(e)}")
                            heatmaps.append(images[idx])  # Fallback to original
                
                if heatmaps:
                    visualizations['heatmaps'] = heatmaps
            
            # Page importance chart
            if 'page_importance' in result and len(result['page_importance']) > 0:
                try:
                    chart = self.visualizer.create_page_importance_chart(
                        result['page_importance'],
                        explanations=result.get('page_importance_explanation', [])
                    )
                    visualizations['importance_chart'] = chart
                except Exception as e:
                    warnings.warn(f"Failed to create importance chart: {str(e)}")
        
        except Exception as e:
            warnings.warn(f"Visualization creation failed: {str(e)}")
        
        return visualizations
    
    def _format_response(
        self,
        result: Dict,
        visualizations: Dict,
        original_images: List[Image.Image]
    ) -> Dict[str, Any]:
        """Format results for Gradio display"""
        
        # Extract main results
        predicted_class = result['predicted_class']
        confidence = result['confidence']
        confidence_level = result.get('confidence_level', 'UNKNOWN')
        num_pages = result['num_pages']
        
        # Create summary markdown
        summary = f"""
# 📄 Classification Results

**Document Type:** `{predicted_class}`  
**Confidence:** {confidence:.1%} ({confidence_level})  
**Number of Pages:** {num_pages}

"""
        
        # Add warning for low confidence
        if confidence < 0.65:
            summary += """
> ⚠️ **Low Confidence Warning**: The model is not very confident about this classification. 
> Manual review is recommended.

"""
        
        # Class probabilities
        summary += "## 📊 Class Probabilities\n\n"
        for cls, prob in sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True):
            bar_width = int(prob * 40)
            bar = "█" * bar_width + "░" * (40 - bar_width)
            emoji = "🟢" if prob == confidence else "⚪"
            summary += f"{emoji} **{cls}:** {prob:.1%} `{bar}`\n\n"
        
        # Page importance
        if 'page_importance_explanation' in result and result['page_importance_explanation']:
            summary += "\n## 📖 Page Importance Analysis\n\n"
            for exp in result['page_importance_explanation']:
                importance_pct = exp.get('percentage', f"{exp['importance']*100:.1f}%")
            summary += f"- **Page {exp['page']}:** {importance_pct}"
            if 'reason' in exp:
                summary += f" - _{exp['reason']}_"
            summary += "\n"

        
        # Technical details
        summary += f"""

---

### 🔬 Technical Details
- Model: LayoutLMv3 + Custom Transformer Aggregator
- Device: {self.device.upper()}
- Pages processed: {num_pages}
- Confidence threshold: 65%
"""
        
        return {
            'summary': summary,
            'confidence': confidence,
            'predicted_class': predicted_class,
            'class_probs': result['probabilities'],
            'heatmaps': visualizations.get('heatmaps', []),
            'importance_chart': visualizations.get('importance_chart'),
            'original_images': original_images,
            'is_confident': confidence >= 0.65
        }
    
    def _create_error_response(self, error_msg: str) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            'summary': f"""
# ❌ Error

**Message:** {error_msg}

### Troubleshooting:
- Ensure the file is a valid PDF or image
- Check that the document contains readable text
- Try a different file format
- Verify the file is not corrupted

If the problem persists, please contact support.
""",
            'confidence': 0.0,
            'predicted_class': 'ERROR',
            'class_probs': {},
            'heatmaps': [],
            'importance_chart': None,
            'original_images': [],
            'is_confident': False
        }


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_gradio_app(
    config_path: str = "config.yaml",
    checkpoint_path: Optional[str] = "checkpoints/best_model.pth"
) -> gr.Blocks:
    """
    Create Gradio interface
    
    Args:
        config_path: Path to config file
        checkpoint_path: Path to trained model checkpoint
    """
    
    # Initialize application
    print("Initializing application...")
    try:
        app = InsuranceDocumentApp(
            config_path=config_path,
            checkpoint_path=checkpoint_path
        )
    except Exception as e:
        print(f"Failed to initialize app: {str(e)}")
        raise
    
    # Processing function for Gradio
    def classify_document(file, show_viz):
        """Gradio callback function"""
        if file is None:
            return (
                "# ⚠️ No File Uploaded\n\nPlease upload a PDF or image document.",
                [],
                None,
                0.0
            )
        
        # Process document
        results = app.process_document(file, return_visualizations=show_viz)
        
        # Extract outputs
        summary = results.get('summary', '# Error\n\nNo results available')
        heatmaps = results.get('heatmaps', [])
        original = results.get('original_images', [])
        chart = results.get('importance_chart')
        confidence = results.get('confidence', 0.0)
        
        # Create gallery
        gallery_images = []
        for idx, orig in enumerate(original):
            gallery_images.append((orig, f"Page {idx+1} - Original"))
        
        for idx, heat in enumerate(heatmaps):
            gallery_images.append((heat, f"Page {idx+1} - Attention Heatmap"))
        
        return summary, gallery_images, chart, confidence
    
    # Create interface
    with gr.Blocks(
        title="Insurance Document Classifier",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {font-family: 'Arial', sans-serif;}
        .output-markdown h1 {color: #2c3e50;}
        .output-markdown h2 {color: #34495e;}
        """
    ) as demo:
        
        gr.Markdown("""
        # 🏥 Insurance Document Classifier
        
        **AI-powered document classification with explainable attention visualization**
        
        Upload insurance documents (claim forms, invoices, inspection reports) as PDF or images.
        The system will classify the document type, show confidence scores, and highlight important regions.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="📎 Upload Document",
                    file_types=[".pdf", ".png", ".jpg", ".jpeg"],
                    type="filepath"
                )
                
                show_viz_checkbox = gr.Checkbox(
                    label="🎨 Generate Visualizations",
                    value=True,
                    info="Show attention heatmaps and page importance analysis"
                )
                
                classify_btn = gr.Button(
                    "🔍 Classify Document",
                    variant="primary",
                    size="lg"
                )
                
                gr.Markdown("""
                ### 📋 Supported Document Types:
                - Claim Forms
                - Inspection Reports
                - Invoices
                
                ### 📁 Accepted Formats:
                - PDF (multi-page supported)
                - PNG, JPG, JPEG images
                
                ### ⚙️ Model Status:
                """ + (
                    "✅ Trained model loaded" if checkpoint_path and Path(checkpoint_path).exists() 
                    else "⚠️ Using untrained model (demo mode)"
                ))
            
            with gr.Column(scale=2):
                summary_output = gr.Markdown(
                    label="Classification Results",
                    value="Upload a document to begin..."
                )
                
                confidence_output = gr.Number(
                    label="Confidence Score",
                    visible=False
                )
        
        with gr.Row():
            gallery_output = gr.Gallery(
                label="📸 Document Pages & Attention Heatmaps",
                columns=2,
                rows=2,
                height="auto",
                object_fit="contain",
                show_label=True
            )
        
        with gr.Row():
            chart_output = gr.Image(
                label="📊 Page Importance Analysis",
                type="pil",
                show_label=True
            )
        
        # Event handler
        classify_btn.click(
            fn=classify_document,
            inputs=[file_input, show_viz_checkbox],
            outputs=[summary_output, gallery_output, chart_output, confidence_output]
        )
        
        gr.Markdown("""
        ---
        
        ### 🔬 Technical Architecture
        
        This system uses a hierarchical multi-modal transformer:
        
        1. **LayoutLMv3** (Page Encoder): Fuses text, layout, and visual features
        2. **Custom Transformer Aggregator**: Models cross-page relationships (replaces problematic MiniLM)
        3. **Attention Visualization**: Highlights influential text regions
        4. **Page Importance Scoring**: Identifies key pages in multi-page documents
        
        **Technologies:**
        - `microsoft/layoutlmv3-base` - Multi-modal document understanding
        - `PaddleOCR` - Text extraction
        - `PyTorch` - Deep learning framework
        
        **Improvements in this version:**
        - ✅ Fixed untrained model issue (loads checkpoint)
        - ✅ Robust OCR validation
        - ✅ Better error handling
        - ✅ Memory-efficient processing
        - ✅ Comprehensive logging
        """)
    
    return demo


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Insurance Document Classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained model checkpoint (REQUIRED for production)"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create public sharing link"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run on"
    )
    
    args = parser.parse_args()
    
    # Create and launch app
    demo = create_gradio_app(
        config_path=args.config,
        checkpoint_path=args.checkpoint
    )
    
    print("\n" + "=" * 60)
    print("LAUNCHING APPLICATION")
    print("=" * 60)
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True
    )
