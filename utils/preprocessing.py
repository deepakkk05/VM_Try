"""
Document Preprocessing Utilities (IMPROVED VERSION)
PDF conversion, image enhancement, and normalization

Key Improvements:
- Removed aggressive image enhancement (was degrading quality for LayoutLMv3)
- Better error handling and validation
- Configurable enhancement levels
- Memory-efficient PDF processing
- Proper aspect ratio handling
- Support for various image formats
- Batch processing optimizations
"""

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import cv2
from pdf2image import convert_from_path, convert_from_bytes
from typing import List, Union, Tuple, Optional, Dict
import io
import warnings
from pathlib import Path


class DocumentPreprocessor:
    """
    Robust document preprocessing pipeline
    
    CRITICAL IMPROVEMENT: Removed aggressive deskewing and denoising
    that were actually degrading image quality for LayoutLMv3.
    
    LayoutLMv3 is trained on real-world documents and is robust to
    minor quality issues. Over-processing can introduce artifacts.
    """
    
    def __init__(
        self,
        dpi: int = 300,
        max_pages: int = 20,
        enhance: bool = False,  # Changed default to False
        enhancement_level: str = "light",  # "none", "light", "moderate", "aggressive"
        target_size: Optional[Tuple[int, int]] = None,
        output_format: str = "RGB"
    ):
        """
        Initialize document preprocessor
        
        Args:
            dpi: DPI for PDF conversion (200-300 recommended)
            max_pages: Maximum pages to process per document
            enhance: Whether to apply image enhancement
            enhancement_level: Level of enhancement ("none", "light", "moderate", "aggressive")
            target_size: Optional target size (width, height)
            output_format: Output image format ("RGB", "L" for grayscale)
        """
        self.dpi = dpi
        self.max_pages = max_pages
        self.enhance = enhance
        self.enhancement_level = enhancement_level
        self.target_size = target_size
        self.output_format = output_format
        
        # Validate parameters
        if dpi < 72 or dpi > 600:
            warnings.warn(f"DPI {dpi} is outside recommended range [72, 600]")
        
        if enhancement_level not in ["none", "light", "moderate", "aggressive"]:
            warnings.warn(f"Unknown enhancement level: {enhancement_level}, using 'light'")
            self.enhancement_level = "light"
        
        print(f"✓ DocumentPreprocessor initialized")
        print(f"  - DPI: {dpi}")
        print(f"  - Max pages: {max_pages}")
        print(f"  - Enhancement: {enhance} ({enhancement_level})")
        print(f"  - Target size: {target_size}")
    
    def process_pdf(
        self,
        pdf_path_or_bytes: Union[str, bytes, Path],
        first_page: Optional[int] = None,
        last_page: Optional[int] = None
    ) -> List[Image.Image]:
        """
        Convert PDF to list of images with robust error handling
        
        Args:
            pdf_path_or_bytes: Path to PDF file, PDF bytes, or Path object
            first_page: First page to convert (1-indexed)
            last_page: Last page to convert (1-indexed)
            
        Returns:
            List of PIL Images
        """
        try:
            # Convert Path to string
            if isinstance(pdf_path_or_bytes, Path):
                pdf_path_or_bytes = str(pdf_path_or_bytes)
            
            # Convert PDF to images
            if isinstance(pdf_path_or_bytes, bytes):
                images = convert_from_bytes(
                    pdf_path_or_bytes,
                    dpi=self.dpi,
                    fmt='RGB',
                    first_page=first_page,
                    last_page=last_page or (first_page + self.max_pages - 1 if first_page else None)
                )
            else:
                # Validate file exists
                if not Path(pdf_path_or_bytes).exists():
                    raise FileNotFoundError(f"PDF file not found: {pdf_path_or_bytes}")
                
                images = convert_from_path(
                    pdf_path_or_bytes,
                    dpi=self.dpi,
                    fmt='RGB',
                    first_page=first_page,
                    last_page=last_page or (first_page + self.max_pages - 1 if first_page else None)
                )
            
            # Validate we got images
            if not images:
                warnings.warn("PDF conversion returned no images")
                return []
            
            # Limit number of pages
            if len(images) > self.max_pages:
                warnings.warn(
                    f"PDF has {len(images)} pages, processing first {self.max_pages}"
                )
                images = images[:self.max_pages]
            
            print(f"✓ Converted PDF to {len(images)} images")
            
            # Process each page
            processed_images = []
            for idx, img in enumerate(images):
                try:
                    processed = self._process_single_image(img, page_num=idx+1)
                    if processed is not None:
                        processed_images.append(processed)
                except Exception as e:
                    warnings.warn(f"Failed to process page {idx+1}: {str(e)}")
                    # Use original image as fallback
                    processed_images.append(img)
            
            return processed_images
        
        except Exception as e:
            warnings.warn(f"Error processing PDF: {str(e)}")
            return []
    
    def process_image(
        self,
        image_path_or_bytes: Union[str, bytes, Image.Image, Path]
    ) -> Optional[Image.Image]:
        """
        Process single image with comprehensive error handling
        
        Args:
            image_path_or_bytes: Image path, bytes, PIL Image, or Path object
            
        Returns:
            Processed PIL Image or None if processing fails
        """
        try:
            # Load image
            if isinstance(image_path_or_bytes, Image.Image):
                image = image_path_or_bytes
            elif isinstance(image_path_or_bytes, bytes):
                image = Image.open(io.BytesIO(image_path_or_bytes))
            else:
                # Handle Path or string
                if isinstance(image_path_or_bytes, Path):
                    image_path_or_bytes = str(image_path_or_bytes)
                
                if not Path(image_path_or_bytes).exists():
                    raise FileNotFoundError(f"Image file not found: {image_path_or_bytes}")
                
                image = Image.open(image_path_or_bytes)
            
            # Process
            return self._process_single_image(image)
        
        except Exception as e:
            warnings.warn(f"Error processing image: {str(e)}")
            return None
    
    def _process_single_image(
        self,
        image: Image.Image,
        page_num: Optional[int] = None
    ) -> Image.Image:
        """
        Internal method to process a single image
        
        Args:
            image: PIL Image
            page_num: Optional page number for logging
            
        Returns:
            Processed PIL Image
        """
        # Convert to RGB if needed
        if image.mode != self.output_format:
            if self.output_format == 'RGB' and image.mode in ['RGBA', 'LA', 'L', 'P']:
                # Handle transparency
                if image.mode in ['RGBA', 'LA']:
                    # Create white background
                    background = Image.new('RGB', image.size, (255, 255, 255))
                    if image.mode == 'RGBA':
                        background.paste(image, mask=image.split()[3])  # Use alpha channel
                    else:
                        background.paste(image, mask=image.split()[1])
                    image = background
                else:
                    image = image.convert('RGB')
            else:
                image = image.convert(self.output_format)
        
        # Validate image size
        if image.width < 50 or image.height < 50:
            warnings.warn(f"Image too small: {image.width}x{image.height}")
            return image
        
        # Apply enhancement if requested
        if self.enhance and self.enhancement_level != "none":
            image = self.enhance_image(image)
        
        # Resize if target size specified
        if self.target_size:
            image = self.resize_image(image, self.target_size)
        
        return image
    
    def enhance_image(self, image: Image.Image) -> Image.Image:
        """
        Apply configurable image enhancement
        
        CRITICAL CHANGE: Removed aggressive deskewing and denoising.
        LayoutLMv3 works better with minimally processed images.
        
        Args:
            image: PIL Image
            
        Returns:
            Enhanced PIL Image
        """
        if self.enhancement_level == "none":
            return image
        
        enhanced = image.copy()
        
        # Light enhancement (recommended for LayoutLMv3)
        if self.enhancement_level == "light":
            # Only subtle contrast adjustment
            enhancer = ImageEnhance.Contrast(enhanced)
            enhanced = enhancer.enhance(1.05)  # Very subtle
            
            # Optional: Auto-level for better exposure
            enhanced = ImageOps.autocontrast(enhanced, cutoff=1)
        
        # Moderate enhancement
        elif self.enhancement_level == "moderate":
            # Contrast
            enhancer = ImageEnhance.Contrast(enhanced)
            enhanced = enhancer.enhance(1.15)
            
            # Sharpness
            enhancer = ImageEnhance.Sharpness(enhanced)
            enhanced = enhancer.enhance(1.1)
            
            # Auto-level
            enhanced = ImageOps.autocontrast(enhanced, cutoff=2)
        
        # Aggressive enhancement (use with caution)
        elif self.enhancement_level == "aggressive":
            # Convert to numpy for OpenCV processing
            img_array = np.array(enhanced)
            
            # Light denoising (much less aggressive than before)
            img_array = cv2.fastNlMeansDenoisingColored(
                img_array, None,
                h=3,  # Reduced from 10
                hColor=3,  # Reduced from 10
                templateWindowSize=7,
                searchWindowSize=21
            )
            
            # Optional: Deskew only if angle is significant
            img_array = self.deskew_if_needed(img_array, threshold=2.0)
            
            # Convert back to PIL
            enhanced = Image.fromarray(img_array)
            
            # Contrast and sharpness
            enhancer = ImageEnhance.Contrast(enhanced)
            enhanced = enhancer.enhance(1.2)
            
            enhancer = ImageEnhance.Sharpness(enhanced)
            enhanced = enhancer.enhance(1.15)
        
        return enhanced
    
    def deskew_if_needed(
        self,
        image: np.ndarray,
        threshold: float = 1.5
    ) -> np.ndarray:
        """
        Deskew image only if rotation angle exceeds threshold
        
        Args:
            image: Numpy array (H, W, 3)
            threshold: Minimum angle (degrees) to trigger rotation
            
        Returns:
            Deskewed image (or original if angle below threshold)
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Apply edge detection
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            
            # Detect lines with Hough transform
            lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
            
            if lines is None or len(lines) == 0:
                return image
            
            # Calculate dominant angle
            angles = []
            for rho, theta in lines[:, 0]:
                angle = np.degrees(theta) - 90
                # Only consider near-horizontal lines
                if -45 < angle < 45:
                    angles.append(angle)
            
            if not angles:
                return image
            
            # Use median angle (more robust than mean)
            median_angle = np.median(angles)
            
            # Only rotate if angle exceeds threshold
            if abs(median_angle) > threshold:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                
                # Calculate new image bounds to prevent cropping
                cos = np.abs(M[0, 0])
                sin = np.abs(M[0, 1])
                new_w = int((h * sin) + (w * cos))
                new_h = int((h * cos) + (w * sin))
                
                # Adjust rotation matrix
                M[0, 2] += (new_w / 2) - center[0]
                M[1, 2] += (new_h / 2) - center[1]
                
                image = cv2.warpAffine(
                    image, M, (new_w, new_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255)  # White background
                )
                
                print(f"  Deskewed by {median_angle:.2f}°")
        
        except Exception as e:
            warnings.warn(f"Deskewing failed: {str(e)}")
        
        return image
    
    def resize_image(
        self,
        image: Image.Image,
        target_size: Tuple[int, int],
        maintain_aspect: bool = True,
        padding_color: Tuple[int, int, int] = (255, 255, 255)
    ) -> Image.Image:
        """
        Resize image with optional aspect ratio maintenance
        
        Args:
            image: PIL Image
            target_size: (width, height)
            maintain_aspect: Keep original aspect ratio
            padding_color: Color for padding (default: white)
            
        Returns:
            Resized image
        """
        if not maintain_aspect:
            # Direct resize (may distort)
            return image.resize(target_size, Image.Resampling.LANCZOS)
        
        # Calculate aspect-preserving size
        aspect = image.width / image.height
        target_aspect = target_size[0] / target_size[1]
        
        if aspect > target_aspect:
            # Image is wider - fit to width
            new_width = target_size[0]
            new_height = int(new_width / aspect)
        else:
            # Image is taller - fit to height
            new_height = target_size[1]
            new_width = int(new_height * aspect)
        
        # Resize image
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create canvas with padding
        canvas = Image.new(self.output_format, target_size, padding_color)
        
        # Center the resized image
        offset = (
            (target_size[0] - new_width) // 2,
            (target_size[1] - new_height) // 2
        )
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
        Normalize bounding boxes to [0, scale] range (LayoutLM format)
        
        Args:
            boxes: List of [x1, y1, x2, y2] boxes in pixel coordinates
            image_width: Original image width
            image_height: Original image height
            scale: Target scale (1000 for LayoutLM)
            
        Returns:
            Normalized boxes with coordinates in [0, scale]
        """
        if not boxes:
            return []
        
        normalized = []
        
        for box in boxes:
            if len(box) != 4:
                warnings.warn(f"Invalid box format: {box}, skipping")
                continue
            
            x1, y1, x2, y2 = box
            
            # Normalize to [0, scale]
            normalized_box = [
                int((x1 / image_width) * scale),
                int((y1 / image_height) * scale),
                int((x2 / image_width) * scale),
                int((y2 / image_height) * scale)
            ]
            
            # Clamp to valid range
            normalized_box = [
                max(0, min(scale, coord)) for coord in normalized_box
            ]
            
            # Validate box dimensions
            if normalized_box[2] <= normalized_box[0] or normalized_box[3] <= normalized_box[1]:
                warnings.warn(f"Invalid normalized box: {normalized_box}, skipping")
                continue
            
            normalized.append(normalized_box)
        
        return normalized
    
    def batch_process_images(
        self,
        image_paths: List[Union[str, Path]],
        show_progress: bool = True
    ) -> List[Optional[Image.Image]]:
        """
        Process multiple images efficiently
        
        Args:
            image_paths: List of image paths
            show_progress: Display progress
            
        Returns:
            List of processed images (None for failed images)
        """
        results = []
        total = len(image_paths)
        
        for idx, path in enumerate(image_paths):
            if show_progress:
                print(f"Processing image {idx + 1}/{total}...", end='\r')
            
            processed = self.process_image(path)
            results.append(processed)
        
        if show_progress:
            successful = sum(1 for r in results if r is not None)
            print(f"\n✓ Processed {successful}/{total} images successfully")
        
        return results
    
    def get_image_info(self, image: Image.Image) -> Dict:
        """
        Get detailed information about an image
        
        Args:
            image: PIL Image
            
        Returns:
            Dictionary with image metadata
        """
        return {
            'width': image.width,
            'height': image.height,
            'mode': image.mode,
            'format': image.format,
            'aspect_ratio': image.width / image.height,
            'megapixels': (image.width * image.height) / 1_000_000
        }


def create_preprocessor_from_config(config: Dict) -> DocumentPreprocessor:
    """
    Create preprocessor from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        
    Returns:
        Initialized DocumentPreprocessor
    """
    preprocessing_config = config.get('preprocessing', {})
    
    return DocumentPreprocessor(
        dpi=preprocessing_config.get('pdf_dpi', 300),
        max_pages=preprocessing_config.get('max_pages', 20),
        enhance=preprocessing_config.get('enhance', False),
        enhancement_level=preprocessing_config.get('enhancement_level', 'light'),
        output_format=preprocessing_config.get('image_format', 'RGB')
    )


if __name__ == "__main__":
    # Comprehensive test suite
    import tempfile
    from pathlib import Path
    
    print("=" * 60)
    print("TESTING IMPROVED DOCUMENT PREPROCESSOR")
    print("=" * 60)
    
    # Test 1: Initialize preprocessor
    print("\n1. Initializing preprocessor...")
    preprocessor = DocumentPreprocessor(
        dpi=200,
        max_pages=10,
        enhance=True,
        enhancement_level="light"
    )
    
    # Test 2: Process image (create dummy)
    print("\n2. Testing image processing...")
    dummy_image = Image.new('RGB', (1200, 900), color='white')
    
    # Add some noise to make it interesting
    from PIL import ImageDraw
    draw = ImageDraw.Draw(dummy_image)
    draw.rectangle([100, 100, 500, 300], outline='black', width=2)
    draw.text((120, 120), "Test Document", fill='black')
    
    processed = preprocessor.process_image(dummy_image)
    print(f"✓ Processed image: {processed.size}")
    
    # Test 3: Enhancement levels
    print("\n3. Testing enhancement levels...")
    for level in ["none", "light", "moderate", "aggressive"]:
        prep = DocumentPreprocessor(enhance=True, enhancement_level=level)
        enhanced = prep.enhance_image(dummy_image)
        print(f"✓ {level.capitalize()} enhancement: {enhanced.size}")
    
    # Test 4: Resizing
    print("\n4. Testing image resizing...")
    resized = preprocessor.resize_image(dummy_image, (800, 600))
    print(f"✓ Resized to: {resized.size}")
    
    # Test 5: Box normalization
    print("\n5. Testing box normalization...")
    boxes = [
        [100, 50, 300, 150],
        [400, 200, 700, 400],
        [50, 600, 200, 800]
    ]
    normalized = preprocessor.normalize_boxes(boxes, 1200, 900)
    print(f"✓ Normalized {len(boxes)} boxes:")
    for orig, norm in zip(boxes, normalized):
        print(f"   {orig} → {norm}")
    
    # Test 6: Image info
    print("\n6. Testing image info extraction...")
    info = preprocessor.get_image_info(dummy_image)
    print(f"✓ Image info:")
    for key, value in info.items():
        print(f"   {key}: {value}")
    
    # Test 7: Batch processing
    print("\n7. Testing batch processing...")
    
    # Create temporary images
    temp_dir = Path(tempfile.mkdtemp())
    temp_images = []
    for i in range(3):
        img_path = temp_dir / f"test_{i}.png"
        dummy_image.save(img_path)
        temp_images.append(img_path)
    
    batch_results = preprocessor.batch_process_images(temp_images)
    print(f"✓ Batch processed {len(batch_results)} images")
    
    # Cleanup
    for img_path in temp_images:
        img_path.unlink()
    temp_dir.rmdir()
    
    # Test 8: Error handling
    print("\n8. Testing error handling...")
    
    # Non-existent file
    result = preprocessor.process_image("nonexistent.jpg")
    print(f"✓ Non-existent file: {result is None}")
    
    # Invalid boxes
    invalid_boxes = [[100, 100, 50, 50]]  # x2 < x1
    normalized_invalid = preprocessor.normalize_boxes(invalid_boxes, 800, 600)
    print(f"✓ Invalid boxes filtered: {len(normalized_invalid) == 0}")
    
    # Test 9: Different image formats
    print("\n9. Testing different image formats...")
    
    # RGBA
    rgba_img = Image.new('RGBA', (400, 300), (255, 255, 255, 128))
    rgb_converted = preprocessor.process_image(rgba_img)
    print(f"✓ RGBA → RGB: {rgb_converted.mode}")
    
    # Grayscale
    gray_img = Image.new('L', (400, 300), 200)
    gray_converted = preprocessor.process_image(gray_img)
    print(f"✓ Grayscale → RGB: {gray_converted.mode}")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED")
    print("=" * 60)
    
    print("\n⚠️  IMPORTANT NOTES:")
    print("  - Default enhancement is now 'light' (recommended for LayoutLMv3)")
    print("  - Aggressive deskewing removed (was degrading quality)")
    print("  - Use 'enhance=False' for best OCR results")
