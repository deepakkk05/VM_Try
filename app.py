"""
Insurance Document Classifier - Gradio Application
HuggingFace Spaces Deployment
"""

import gradio as gr
import torch
import yaml
import numpy as np
from PIL import Image
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.document_classifier import create_classifier_from_config
from utils.preprocessing import DocumentPreprocessor
from utils.ocr import DocumentOCR
from utils.visualization import AttentionVisualizer


class InsuranceDocumentApp:
    """Main application class"""
    
    def __init__(self, config_path: str = "config.yaml"):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Initialize components
        print("Initializing models...")
        self.classifier = create_classifier_from_config(self.config, self.device)
        
        self.preprocessor = DocumentPreprocessor(
            dpi=self.config['preprocessing']['pdf_dpi'],
            max_pages=self.config['preprocessing']['max_pages'],
            enhance=self.config['preprocessing']['enhance']
        )
        
        self.ocr = DocumentOCR(
            lang=self.config['ocr']['lang'],
            use_angle_cls=self.config['ocr']['use_angle_cls'],
            use_gpu=(self.device == "cuda")
        )
        
        self.visualizer = AttentionVisualizer(
            alpha=self.config['explainability']['heatmap_alpha']
        )
        
        print("✓ Application initialized successfully")
    
    def process_document(self, file, return_visualizations=True):
        """
        Process uploaded document
        
        Args:
            file: Uploaded file (PDF or image)
            return_visualizations: Whether to generate visualizations
            
        Returns:
            Dictionary with classification results
        """
        try:
            # Determine file type
            file_path = file.name if hasattr(file, 'name') else file
            file_ext = Path(file_path).suffix.lower()
            
            # Convert to images
            if file_ext == '.pdf':
                images = self.preprocessor.process_pdf(file_path)
            else:
                img = self.preprocessor.process_image(file_path)
                images = [img] if img else []
            
            if not images:
                return self._create_error_response("Failed to process document")
            
            # Extract text and boxes using OCR
            print(f"Running OCR on {len(images)} pages...")
            ocr_results = self.ocr.batch_extract(images)
            
            words_list = [result[0] for result in ocr_results]
            boxes_list = [result[1] for result in ocr_results]
            
            # Normalize boxes
            normalized_boxes_list = []
            for boxes, image in zip(boxes_list, images):
                normalized = self.preprocessor.normalize_boxes(
                    boxes, image.width, image.height
                )
                normalized_boxes_list.append(normalized)
            
            # Classify document
            print("Classifying document...")
            result = self.classifier.predict(
                images,
                words_list,
                normalized_boxes_list,
                return_explainability=return_visualizations
            )
            
            # Create visualizations
            visualizations = {}
            if return_visualizations and 'token_attentions' in result:
                print("Generating visualizations...")
                
                # Page-level attention heatmaps
                heatmaps = []
                for idx, token_attn in enumerate(result['token_attentions']):
                    heatmap = self.visualizer.create_heatmap_overlay(
                        images[idx],
                        token_attn['attention_scores'],
                        boxes_list[idx]
                    )
                    heatmaps.append(heatmap)
                
                visualizations['heatmaps'] = heatmaps
                
                # Page importance chart
                if 'page_importance' in result:
                    chart = self.visualizer.create_page_importance_chart(
                        result['page_importance'],
                        explanations=result['page_importance_explanation']
                    )
                    visualizations['importance_chart'] = chart
            
            return self._format_response(result, visualizations, images)
        
        except Exception as e:
            print(f"Error processing document: {e}")
            import traceback
            traceback.print_exc()
            return self._create_error_response(str(e))
    
    def _format_response(self, result, visualizations, original_images):
        """Format results for Gradio display"""
        
        # Main prediction
        predicted_class = result['predicted_class']
        confidence = result['confidence']
        confidence_level = self.classifier.get_confidence_level(confidence)
        
        # Create summary text
        summary = f"""
# 📄 Classification Results

**Document Type:** {predicted_class}  
**Confidence:** {confidence:.1%} ({confidence_level})  
**Number of Pages:** {result['num_pages']}

## Class Probabilities
"""
        
        for cls, prob in result['probabilities'].items():
            bar_width = int(prob * 50)
            bar = "█" * bar_width + "░" * (50 - bar_width)
            summary += f"\n**{cls}:** {prob:.1%} {bar}"
        
        # Page importance section
        if 'page_importance_explanation' in result:
            summary += "\n\n## 📊 Page Importance Analysis\n"
            for exp in result['page_importance_explanation']:
                summary += f"\n- **Page {exp['page']}:** {exp['importance']:.1%} - _{exp['reason']}_"
        
        # Prepare outputs
        outputs = {
            'summary': summary,
            'confidence': confidence,
            'class_probs': result['probabilities']
        }
        
        # Add visualizations
        if visualizations:
            if 'heatmaps' in visualizations:
                outputs['heatmaps'] = visualizations['heatmaps']
            if 'importance_chart' in visualizations:
                outputs['importance_chart'] = visualizations['importance_chart']
            outputs['original_images'] = original_images
        
        return outputs
    
    def _create_error_response(self, error_msg):
        """Create error response"""
        return {
            'summary': f"❌ **Error:** {error_msg}",
            'confidence': 0.0,
            'class_probs': {},
            'heatmaps': [],
            'importance_chart': None,
            'original_images': []
        }


# Initialize application
print("=" * 60)
print("Insurance Document Classifier - Starting...")
print("=" * 60)

app = InsuranceDocumentApp()


# Define Gradio interface
def classify_document(file, show_viz):
    """Gradio processing function"""
    if file is None:
        return "Please upload a document", None, None, None
    
    results = app.process_document(file, return_visualizations=show_viz)
    
    summary = results.get('summary', 'No results')
    
    # Prepare gallery images
    heatmaps = results.get('heatmaps', [])
    original = results.get('original_images', [])
    chart = results.get('importance_chart')
    
    # Combine originals and heatmaps for gallery
    gallery_images = []
    for idx, (orig, heat) in enumerate(zip(original, heatmaps)):
        gallery_images.append((orig, f"Page {idx+1} - Original"))
        gallery_images.append((heat, f"Page {idx+1} - Attention Heatmap"))
    
    return summary, gallery_images, chart, results.get('confidence', 0.0)


# Create Gradio interface
with gr.Blocks(title="Insurance Document Classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 Insurance Document Classifier
    
    **AI-powered document classification with explainable attention visualization**
    
    Upload insurance documents (claim forms, invoices, inspection reports) as PDF or images.
    The system will:
    - Classify the document type
    - Show confidence scores
    - Highlight important text regions (attention heatmaps)
    - Analyze page-level importance
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📎 Upload Document",
                file_types=[".pdf", ".png", ".jpg", ".jpeg"],
                type="filepath"
            )
            
            show_viz_checkbox = gr.Checkbox(
                label="Generate Visualizations",
                value=True,
                info="Show attention heatmaps and page importance"
            )
            
            classify_btn = gr.Button("🔍 Classify Document", variant="primary", size="lg")
            
            gr.Markdown("""
            ### Supported Document Types:
            - 📋 Claim Forms
            - 🔍 Inspection Reports  
            - 🧾 Invoices
            
            ### Accepted Formats:
            - PDF (multi-page supported)
            - PNG, JPG images
            """)
        
        with gr.Column(scale=2):
            summary_output = gr.Markdown(label="Classification Results")
            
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
            object_fit="contain"
        )
    
    with gr.Row():
        chart_output = gr.Image(
            label="📊 Page Importance Analysis",
            type="pil"
        )
    
    # Examples
    # gr.Markdown("## 📁 Example Documents")
    # gr.Examples(
    #     examples=[
    #         ["data/sample_documents/claim_form.pdf"],
    #         ["data/sample_documents/invoice.pdf"],
    #         ["data/sample_documents/inspection_report.pdf"]
    #     ],
    #     inputs=file_input,
    #     label="Try these examples (if available)"
    # )
    
    # Event handler
    classify_btn.click(
        fn=classify_document,
        inputs=[file_input, show_viz_checkbox],
        outputs=[summary_output, gallery_output, chart_output, confidence_output]
    )
    
    gr.Markdown("""
    ---
    ### 🔬 Technical Details
    
    This system uses a hierarchical multi-modal transformer architecture:
    - **LayoutLMv3**: Fuses text, layout, and visual features from document pages
    - **MiniLM Aggregator**: Models cross-page relationships for multi-page documents
    - **Attention Visualization**: Shows which text regions influenced the classification
    - **Page Importance Scoring**: Identifies key pages in multi-page documents
    
    **Models used:**
    - `microsoft/layoutlmv3-base` (Page encoder)
    - `sentence-transformers/all-MiniLM-L6-v2` (Aggregator)
    - `PaddleOCR` (Text extraction)
    """)


# Launch application
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )