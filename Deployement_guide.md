# 🚀 Deployment Guide - Insurance Document Classifier

Complete guide for deploying to HuggingFace Spaces and other platforms

---

## 📋 Table of Contents

1. [HuggingFace Spaces (Recommended)](#huggingface-spaces)
2. [Local Development](#local-development)
3. [Docker Deployment](#docker-deployment)
4. [AWS/Cloud Deployment](#cloud-deployment)
5. [Troubleshooting](#troubleshooting)

---

## 🤗 HuggingFace Spaces

### Method 1: Web Interface (Easiest)

#### Step 1: Create Space

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"**
3. Fill in details:
   ```
   Owner: [Your Username]
   Space name: insurance-document-classifier
   License: MIT
   Select SDK: Gradio
   Space hardware: CPU basic (free) or CPU upgrade ($0.60/hr) or T4 small ($0.60/hr)
   ```
4. Click **"Create Space"**

#### Step 2: Upload Files via Web UI

1. Click **"Files"** tab in your Space
2. Click **"Add file" → "Upload files"**
3. Upload all project files:
   ```
   ✓ app.py
   ✓ requirements.txt
   ✓ config.yaml
   ✓ README.md
   ✓ models/__init__.py
   ✓ models/layoutlmv3_encoder.py
   ✓ models/multipage_aggregator.py
   ✓ models/document_classifier.py
   ✓ utils/__init__.py
   ✓ utils/preprocessing.py
   ✓ utils/ocr.py
   ✓ utils/visualization.py
   ```

4. Click **"Commit changes to main"**

#### Step 3: Wait for Build

- Space will automatically build (2-3 minutes)
- First run downloads models (~5 minutes)
- Monitor logs in **"Logs"** tab

#### Step 4: Access Your App

Your app is now live at:
```
https://huggingface.co/spaces/YOUR_USERNAME/insurance-document-classifier
```

---

### Method 2: Git Command Line (Advanced)

#### Step 1: Install Git LFS

```bash
# Ubuntu/Debian
sudo apt-get install git-lfs

# macOS
brew install git-lfs

# Initialize
git lfs install
```

#### Step 2: Clone Your Space

```bash
# Get your Space URL from HuggingFace
git clone https://huggingface.co/spaces/YOUR_USERNAME/insurance-document-classifier
cd insurance-document-classifier
```

#### Step 3: Add Files

```bash
# Copy project files
cp -r /path/to/your/project/* .

# Add all files
git add .

# Commit
git commit -m "Initial deployment"

# Push to HuggingFace
git push
```

#### Step 4: Monitor Deployment

```bash
# Check Space logs
huggingface-cli space logs YOUR_USERNAME/insurance-document-classifier
```

---

### Method 3: GitHub Integration (Best for CI/CD)

#### Step 1: Setup GitHub Repository

```bash
# Create repo on GitHub
# Clone locally
git clone https://github.com/YOUR_USERNAME/insurance-doc-classifier
cd insurance-doc-classifier

# Add files and push
git add .
git commit -m "Initial commit"
git push
```

#### Step 2: Link to HuggingFace

1. In your HuggingFace Space, go to **"Settings"**
2. Scroll to **"Repository"**
3. Click **"Link to GitHub"**
4. Authorize and select your repository
5. Enable **"Automatic sync"**

Now every push to GitHub auto-deploys to HuggingFace!

---

## 💻 Local Development

### Setup

```bash
# Clone project
git clone <your-repo>
cd insurance-doc-classifier

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install system dependencies
# Ubuntu/Debian
sudo apt-get install poppler-utils

# macOS
brew install poppler
```

### Run Application

```bash
# Standard run
python app.py

# Custom port
python app.py --server-port 8080

# With auto-reload (development)
gradio app.py
```

### Development Mode

```python
# app.py - modify launch settings
demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    debug=True  # Enable for development
)
```

---

## 🐳 Docker Deployment

### Dockerfile

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose port
EXPOSE 7860

# Set environment variables
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Run application
CMD ["python", "app.py"]
```

### Build & Run

```bash
# Build image
docker build -t insurance-doc-classifier .

# Run container
docker run -p 7860:7860 insurance-doc-classifier

# Run with GPU support
docker run --gpus all -p 7860:7860 insurance-doc-classifier
```

### Docker Compose

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  app:
    build: .
    ports:
      - "7860:7860"
    volumes:
      - ./data:/app/data
      - ./outputs:/app/outputs
    environment:
      - TRANSFORMERS_CACHE=/app/cache
    restart: unless-stopped
```

Run:
```bash
docker-compose up -d
```

---

## ☁️ Cloud Deployment

### AWS EC2

#### 1. Launch EC2 Instance

```bash
# Instance type: t3.large (CPU) or g4dn.xlarge (GPU)
# AMI: Ubuntu 22.04 LTS
# Storage: 30GB minimum
```

#### 2. Connect and Setup

```bash
# SSH to instance
ssh -i your-key.pem ubuntu@your-instance-ip

# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install Python
sudo apt-get install python3.10 python3-pip -y

# Install system dependencies
sudo apt-get install poppler-utils libgl1-mesa-glx -y

# Clone repository
git clone <your-repo>
cd insurance-doc-classifier

# Install Python dependencies
pip3 install -r requirements.txt

# Run application
python3 app.py
```

#### 3. Setup as Service

Create `/etc/systemd/system/doc-classifier.service`:

```ini
[Unit]
Description=Insurance Document Classifier
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/insurance-doc-classifier
ExecStart=/usr/bin/python3 /home/ubuntu/insurance-doc-classifier/app.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable service:
```bash
sudo systemctl enable doc-classifier
sudo systemctl start doc-classifier
sudo systemctl status doc-classifier
```

#### 4. Configure Nginx (Optional)

```bash
# Install Nginx
sudo apt-get install nginx -y

# Configure
sudo nano /etc/nginx/sites-available/doc-classifier
```

Add:
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
    }
}
```

Enable:
```bash
sudo ln -s /etc/nginx/sites-available/doc-classifier /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

---

### Google Cloud Run

#### 1. Prepare Dockerfile

Use the Docker section above

#### 2. Build and Push

```bash
# Set project
gcloud config set project YOUR_PROJECT_ID

# Build
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/doc-classifier

# Deploy
gcloud run deploy doc-classifier \
  --image gcr.io/YOUR_PROJECT_ID/doc-classifier \
  --platform managed \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --port 7860 \
  --allow-unauthenticated
```

---

### Azure Container Instances

```bash
# Login
az login

# Create resource group
az group create --name doc-classifier-rg --location eastus

# Create container
az container create \
  --resource-group doc-classifier-rg \
  --name doc-classifier \
  --image your-dockerhub-username/doc-classifier \
  --cpu 2 \
  --memory 4 \
  --ports 7860 \
  --dns-name-label doc-classifier-unique
```

---

## 🔧 Troubleshooting

### Issue: Models Not Downloading

**Problem**: `Connection timeout` or `403 Forbidden`

**Solution**:
```python
# In app.py, add retry logic
from huggingface_hub import snapshot_download
import time

for attempt in range(3):
    try:
        snapshot_download("microsoft/layoutlmv3-base")
        break
    except Exception as e:
        if attempt < 2:
            time.sleep(10)
        else:
            raise
```

---

### Issue: Out of Memory

**Problem**: `CUDA out of memory` or killed process

**Solution 1**: Use CPU
```python
device = "cpu"
```

**Solution 2**: Reduce batch size
```python
# Process pages one at a time
for image in images:
    result = encoder.encode_page(image, ...)
```

**Solution 3**: Upgrade hardware (HuggingFace Spaces)
- Go to Space Settings → Hardware
- Select "CPU upgrade" or "T4 small (GPU)"

---

### Issue: Slow Inference

**Problem**: Takes >10 seconds per document

**Solutions**:
1. Use GPU hardware
2. Reduce image DPI:
   ```yaml
   # config.yaml
   preprocessing:
     pdf_dpi: 150  # Lower from 300
   ```
3. Enable model caching:
   ```python
   @st.cache_resource
   def load_model():
       return DocumentClassifier(...)
   ```

---

### Issue: Poppler Not Found

**Problem**: `pdf2image` fails with "poppler not found"

**Solution**:

**Ubuntu/Debian:**
```bash
sudo apt-get install poppler-utils
```

**macOS:**
```bash
brew install poppler
```

**Windows:**
1. Download from: https://github.com/oschwartz10612/poppler-windows/releases
2. Extract to `C:\Program Files\poppler`
3. Add to PATH: `C:\Program Files\poppler\Library\bin`

**Docker:**
```dockerfile
RUN apt-get install -y poppler-utils
```

---

### Issue: PaddleOCR Errors

**Problem**: "module 'paddle' has no attribute 'Tensor'"

**Solution**: Reinstall PaddlePaddle
```bash
pip uninstall paddlepaddle paddleocr -y
pip install paddlepaddle==2.5.0
pip install paddleocr==2.7.0
```

---

## 📊 Monitoring

### HuggingFace Spaces

View logs:
```bash
# Web UI: Go to Space → Logs tab

# CLI
huggingface-cli space logs YOUR_USERNAME/insurance-document-classifier --follow
```

### Custom Monitoring

Add to `app.py`:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def classify_document(file):
    logger.info(f"Processing document: {file.name}")
    try:
        result = app.process_document(file)
        logger.info(f"Classification: {result['predicted_class']}")
        return result
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        raise
```

---

## 🔐 Security

### API Keys (if needed)

Don't commit secrets! Use environment variables:

```python
# app.py
import os

api_key = os.getenv("HUGGINGFACE_TOKEN")
```

Set in HuggingFace:
1. Space Settings → Repository secrets
2. Add: `HUGGINGFACE_TOKEN = your_token`

---

## ✅ Deployment Checklist

Before deploying:

- [ ] All dependencies in `requirements.txt`
- [ ] Config file present (`config.yaml`)
- [ ] README with usage instructions
- [ ] Test with sample documents
- [ ] Check model licenses (commercial use allowed?)
- [ ] Set appropriate hardware tier
- [ ] Configure secrets/environment variables
- [ ] Add monitoring/logging
- [ ] Test error handling
- [ ] Verify mobile responsiveness (Gradio)

---

## 📈 Scaling Considerations

For high-traffic production use:

1. **Load Balancing**: Deploy multiple instances behind load balancer
2. **Caching**: Cache model outputs for identical documents
3. **Queue System**: Use Celery/RabbitMQ for async processing
4. **API Mode**: Convert to FastAPI for REST API
5. **Database**: Store results in PostgreSQL/MongoDB
6. **CDN**: Serve static assets via CDN

---

## 📞 Support

Need help deploying?

- **HuggingFace**: https://huggingface.co/docs/hub/spaces
- **Gradio**: https://gradio.app/guides/
- **Issues**: Open issue on GitHub

---

**Happy Deploying! 🚀**