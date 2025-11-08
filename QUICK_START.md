# ⚡ Quick Start Guide

Get the Insurance Document Classifier running in 5 minutes!

---

## 🎯 Choose Your Path

### Path 1: HuggingFace Spaces (No Setup Required) ⭐ RECOMMENDED

1. **Visit**: https://huggingface.co/spaces/YOUR_USERNAME/insurance-document-classifier
2. **Upload**: Drop your PDF or image
3. **Click**: "Classify Document"
4. **Done**: View results and explanations

---

### Path 2: Local Installation (5 Minutes)

#### Prerequisites
- Python 3.10+
- 4GB RAM minimum

#### Commands

```bash
# 1. Clone repository
git clone <your-repo-url>
cd insurance-doc-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Poppler (PDF support)
# Ubuntu/Debian:
sudo apt-get install poppler-utils

# macOS:
brew install poppler

# Windows: Download from https://blog.alivate.com.au/poppler-windows/

# 4. Run application
python app.py

# 5. Open browser to http://localhost:7860
```

**That's it!** 🎉

---

## 📖 Basic Usage

### Via Gradio Interface

1. **Upload Document**
   - Click "Upload Document" button
   - Select PDF, PNG, or JPG file
   - Multi-page PDFs supported (up to 20 pages)

2. **Configure Options**
   - ☑️ "Generate Visualizations" - Shows attention heatmaps

3. **Classify**
   - Click "🔍 Classify Document"
   - Wait 2-5 seconds for results

4. **View Results**
   - **Classification**: Document type and confidence
   - **Attention Maps**: Visual highlights of important regions
   - **Page Importance**: Which pages mattered most

---

### Via Python Code

```python
from models.document_classifier import DocumentClassifier
from utils.preprocessing import DocumentPreprocessor
from utils.ocr import DocumentOCR

# Initialize (one-time setup)
classifier = DocumentClassifier(
    num_classes=3,
    class_names=["Claim Form", "Invoice", "Inspection Report"]
)
preprocessor = DocumentPreprocessor()
ocr = DocumentOCR()

# Process document
images = preprocessor.process_pdf("claim.pdf")
words_list, boxes_list = [], []
for img in images:
    words, boxes = ocr.extract_text_and_boxes(img)
    words_list.append(words)
    boxes_list.append(preprocessor.normalize_boxes(
        boxes, img.width, img.height
    ))

# Classify
result = classifier.predict(images, words_list, boxes_list)

# Results
print(f"Type: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.1%}")
```

---

## 🔧 Common Tasks

### Change Document Classes

Edit `config.yaml`:

```yaml
classes:
  - "Claim Form"
  - "Policy Document"  # Changed
  - "Invoice"
  - "Application"      # Added
```

Update classifier:
```python
classifier = DocumentClassifier(
    num_classes=4,  # Update count
    class_names=["Claim Form", "Policy Document", "Invoice", "Application"]
)
```

---

### Process Single Image

```python
from PIL import Image

image = Image.open("document.jpg")
words, boxes = ocr.extract_text_and_boxes(image)
normalized_boxes = preprocessor.normalize_boxes(
    boxes, image.width, image.height
)

result = classifier.predict([image], [words], [normalized_boxes])
```

---

### Batch Processing

```python
import os

pdf_dir = "documents/"
for filename in os.listdir(pdf_dir):
    if filename.endswith(".pdf"):
        path = os.path.join(pdf_dir, filename)
        
        # Process
        images = preprocessor.process_pdf(path)
        words_list, boxes_list = [], []
        for img in images:
            words, boxes = ocr.extract_text_and_boxes(img)
            words_list.append(words)
            boxes_list.append(preprocessor.normalize_boxes(
                boxes, img.width, img.height
            ))
        
        # Classify
        result = classifier.predict(images, words_list, boxes_list)
        
        print(f"{filename}: {result['predicted_class']} ({result['confidence']:.1%})")
```

---

### Save Visualizations

```python
from utils.visualization import AttentionVisualizer

viz = AttentionVisualizer()

# Get attention scores from classification
result = classifier.predict(images, words_list, boxes_list)

# Create heatmaps
for idx, token_attn in enumerate(result['token_attentions']):
    heatmap = viz.create_heatmap_overlay(
        images[idx],
        token_attn['attention_scores'],
        boxes_list[idx]
    )
    heatmap.save(f"output_page_{idx+1}.png")
```

---

## 🐛 Quick Troubleshooting

### Problem: "ModuleNotFoundError: No module named 'pdf2image'"
```bash
pip install pdf2image
sudo apt-get install poppler-utils  # Linux
# or brew install poppler  # macOS
```

### Problem: "CUDA out of memory"
```python
# Use CPU instead
device = "cpu"
classifier = DocumentClassifier(device="cpu")
```

### Problem: "Models downloading too slow"
```bash
# Use HuggingFace mirror
export HF_ENDPOINT=https://hf-mirror.com
```

### Problem: "OCR not detecting text"
```yaml
# config.yaml - Lower thresholds
ocr:
  det_db_thresh: 0.2  # More sensitive
```

---

## 📊 Understanding Results

### Confidence Levels

| Score | Level | Action |
|-------|-------|--------|
| ≥85% | HIGH | ✅ Auto-process |
| 65-85% | MEDIUM | ⚠️ Flag for review |
| 45-65% | LOW | 👁️ Human review |
| <45% | VERY LOW | ❌ Manual classification |

### Attention Heatmap Colors

- 🔴 **Red**: High importance (0.8-1.0)
- 🟠 **Orange**: Medium importance (0.5-0.8)
- 🟡 **Yellow**: Low importance (0.2-0.5)
- ⚪ **White**: Minimal importance (0.0-0.2)

---

## 🎓 Next Steps

1. **Read Full Documentation**: See `README.md`
2. **Customize Models**: Edit `config.yaml`
3. **Deploy to Production**: Follow `DEPLOYMENT_GUIDE.md`
4. **Explore Architecture**: Review documentation in `models/`

---

## 📞 Get Help

- **Documentation**: `README.md`
- **Issues**: GitHub Issues
- **Community**: HuggingFace Discussions

---

## 🎉 You're Ready!

Start classifying documents with AI-powered accuracy and explainability.

**Happy Classifying! 📄✨**