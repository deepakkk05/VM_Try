"""
Document Preprocessing Utilities
PDF conversion, image enhancement, and normalization
"""

import numpy as np
from PIL import Image, ImageEnhance
import cv2
from pdf2image import convert_from_path, convert_from_bytes
from typing import List, Union, Tuple
import io


class DocumentPreprocessor:
    """
    Handles document preprocessing pipeline
    """
    
    def __init__(
        self,
        dpi: int = 300,
        max_pages: int = 20,
        enhance: bool = True,
        target_size: Tuple[int, int] = None
    ):
        self.dpi = dpi
        self.max_pages = max_pages
        self.enhance = enhance
        self.target_size = target_size
    
    def process_pdf(self, pdf_path_or_bytes: Union[str, bytes]) -> List[Image.Image]:
        """
        Convert PDF to list of images
        
        Args:
            pdf_path_or_bytes: Path to PDF file or PDF bytes
            
        Returns:
            List of PIL Images
        """
        try:
            if isinstance(pdf_path_or_bytes, bytes):
                images = convert_from_bytes(
                    pdf_path_or_bytes,
                    dpi=self.dpi,
                    fmt='RGB'
                )
            else:
                images = convert_from_path(
                    pdf_path_or_bytes,
                    dpi=self.dpi,
                    fmt='RGB'
                )
            
            # Limit number of pages
            if len(images) > self.max_pages:
                print(f"Warning: PDF has {len(images)} pages, processing first {self.max_pages}")
                images = images[:self.max_pages]
            
            # Enhance if requested
            if self.enhance:
                images = [self.enhance_image(img) for img in images]
            
            return images
        
        except Exception as e:
            print(f"Error processing PDF: {e}")
            return []
    
    def process_image(self, image_path_or_bytes: Union[str, bytes, Image.Image]) -> Image.Image:
        """
        Process single image
        
        Args:
            image_path_or_bytes: Image path, bytes, or PIL Image
            
        Returns:
            Processed PIL Image
        """
        try:
            if isinstance(image_path_or_bytes, Image.Image):
                image = image_path_or_bytes
            elif isinstance(image_path_or_bytes, bytes):
                image = Image.open(io.BytesIO(image_path_or_bytes))
            else:
                image = Image.open(image_path_or_bytes)
            
            # Convert to RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Enhance
            if self.enhance:
                image = self.enhance_image(image)
            
            # Resize if target size specified
            if self.target_size:
                image = self.resize_image(image, self.target_size)
            
            return image
        
        except Exception as e:
            print(f"Error processing image: {e}")
            return None
    
    def enhance_image(self, image: Image.Image) -> Image.Image:
        """
        Enhance image quality
        
        Args:
            image: PIL Image
            
        Returns:
            Enhanced PIL Image
        """
        # Convert to numpy for OpenCV processing
        img_array = np.array(image)
        
        # Deskew (straighten rotated documents)
        img_array = self.deskew(img_array)
        
        # Denoise
        img_array = cv2.fastNlMeansDenoisingColored(img_array, None, 10, 10, 7, 21)
        
        # Convert back to PIL
        enhanced = Image.fromarray(img_array)
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(enhanced)
        enhanced = enhancer.enhance(1.2)
        
        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(enhanced)
        enhanced = enhancer.enhance(1.1)
        
        return enhanced
    
    def deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Deskew rotated document using Hough transform
        
        Args:
            image: Numpy array (H, W, 3)
            
        Returns:
            Deskewed image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
        
        if lines is not None:
            # Calculate dominant angle
            angles = []
            for rho, theta in lines[:, 0]:
                angle = np.degrees(theta) - 90
                if -45 < angle < 45:
                    angles.append(angle)
            
            if angles:
                median_angle = np.median(angles)
                
                # Rotate image if angle is significant
                if abs(median_angle) > 0.5:
                    (h, w) = image.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                    image = cv2.warpAffine(
                        image, M, (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE
                    )
        
        return image
    
    def resize_image(self, image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: PIL Image
            target_size: (width, height)
            
        Returns:
            Resized image
        """
        # Calculate aspect ratio
        aspect = image.width / image.height
        target_aspect = target_size[0] / target_size[1]
        
        if aspect > target_aspect:
            # Image is wider
            new_width = target_size[0]
            new_height = int(new_width / aspect)
        else:
            # Image is taller
            new_height = target_size[1]
            new_width = int(new_height * aspect)
        
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        
        # Create blank canvas and paste resized image
        canvas = Image.new('RGB', target_size, (255, 255, 255))
        offset = ((target_size[0] - new_width) // 2, (target_size[1] - new_height) // 2)
        canvas.paste(resized, offset)
        
        return canvas
    
    def normalize_boxes(
        self,
        boxes: List[List[int]],
        image_width: int,
        image_height: int,
        scale: int = 1000
    ) -> List[List[int]]:
        """
        Normalize bounding boxes to [0, scale] range
        
        Args:
            boxes: List of [x1, y1, x2, y2] boxes
            image_width: Original image width
            image_height: Original image height
            scale: Target scale (default 1000 for LayoutLM)
            
        Returns:
            Normalized boxes
        """
        normalized = []
        for box in boxes:
            x1, y1, x2, y2 = box
            normalized_box = [
                int((x1 / image_width) * scale),
                int((y1 / image_height) * scale),
                int((x2 / image_width) * scale),
                int((y2 / image_height) * scale)
            ]
            # Ensure boxes are valid
            normalized_box = [
                max(0, min(scale, coord)) for coord in normalized_box
            ]
            normalized.append(normalized_box)
        
        return normalized


if __name__ == "__main__":
    # Test preprocessing
    preprocessor = DocumentPreprocessor()
    
    # Test with dummy image
    dummy_image = Image.new('RGB', (800, 600), color='white')
    processed = preprocessor.process_image(dummy_image)
    print(f"Processed image size: {processed.size}")
    
    # Test box normalization
    boxes = [[100, 50, 200, 100], [300, 200, 500, 350]]
    normalized = preprocessor.normalize_boxes(boxes, 800, 600)
    print(f"Normalized boxes: {normalized}")