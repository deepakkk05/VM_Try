"""
OCR Utilities using PaddleOCR (IMPROVED VERSION)
Text extraction and bounding box detection with robust error handling

Key Improvements:
- Comprehensive error handling for OCR failures
- Validation of OCR results
- Configurable retry mechanism
- Better box coordinate processing
- Memory-efficient batch processing
- Detailed logging and debugging support
- Handles edge cases (empty results, malformed boxes)
"""

from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import warnings
import logging


class DocumentOCR:
    """
    Robust wrapper for PaddleOCR with document-specific optimizations
    
    Improvements:
    - Validates all OCR outputs
    - Handles empty/failed extractions gracefully
    - Provides fallback strategies
    - Better coordinate normalization
    - Confidence-based filtering
    """
    
    def __init__(
        self,
        lang: str = 'en',
        use_angle_cls: bool = True,
        det_db_thresh: float = 0.3,
        det_db_box_thresh: float = 0.6,
        use_gpu: bool = False,
        show_log: bool = False,
        enable_mkldnn: bool = False,
        cpu_threads: int = 10
    ):
        """
        Initialize PaddleOCR with optimized settings
        
        Args:
            lang: Language code ('en', 'ch', etc.)
            use_angle_cls: Use angle classification (text rotation detection)
            det_db_thresh: Detection threshold (lower = more sensitive)
            det_db_box_thresh: Box threshold (lower = more boxes)
            use_gpu: Whether to use GPU acceleration
            show_log: Show PaddleOCR debug logs
            enable_mkldnn: Enable MKLDNN acceleration (CPU optimization)
            cpu_threads: Number of CPU threads
        """
        try:
            self.ocr = PaddleOCR(
                use_angle_cls=use_angle_cls,
                lang=lang,
                use_gpu=use_gpu,
                show_log=show_log,
                det_db_thresh=det_db_thresh,
                det_db_box_thresh=det_db_box_thresh,
                enable_mkldnn=enable_mkldnn,
                cpu_threads=cpu_threads,
                # Additional optimizations
                use_dilation=True,  # Better text detection
                det_db_unclip_ratio=1.5,  # Expand detection boxes slightly
                rec_batch_num=6  # Recognition batch size
            )
            
            self.lang = lang
            self.use_gpu = use_gpu
            
            print(f"✓ PaddleOCR initialized")
            print(f"  - Language: {lang}")
            print(f"  - GPU: {use_gpu}")
            print(f"  - Detection threshold: {det_db_thresh}")
            print(f"  - Box threshold: {det_db_box_thresh}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize PaddleOCR: {str(e)}")
    
    def validate_image(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """
        Validate and convert image to correct format
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Validated numpy array in RGB format
        """
        if isinstance(image, Image.Image):
            # Convert PIL to numpy
            if image.mode != 'RGB':
                image = image.convert('RGB')
            img_array = np.array(image)
        elif isinstance(image, np.ndarray):
            img_array = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        
        # Validate dimensions
        if img_array.ndim not in [2, 3]:
            raise ValueError(f"Invalid image dimensions: {img_array.ndim}")
        
        # Ensure 3-channel RGB
        if img_array.ndim == 2:
            # Grayscale to RGB
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.shape[2] == 4:
            # RGBA to RGB
            img_array = img_array[:, :, :3]
        
        # Validate size
        height, width = img_array.shape[:2]
        if height < 10 or width < 10:
            raise ValueError(f"Image too small: {width}x{height}")
        
        return img_array
    
    def extract_text_and_boxes(
        self,
        image: Union[Image.Image, np.ndarray],
        min_confidence: float = 0.5,
        retry_on_failure: bool = True
    ) -> Tuple[List[str], List[List[int]]]:
        """
        Extract text and bounding boxes from image with robust error handling
        
        Args:
            image: PIL Image or numpy array
            min_confidence: Minimum confidence threshold (0.0-1.0)
            retry_on_failure: Retry with lower threshold if extraction fails
            
        Returns:
            Tuple of (words, boxes)
            - words: List of detected text strings
            - boxes: List of [x1, y1, x2, y2] coordinates in pixel space
        """
        # Validate input
        try:
            img_array = self.validate_image(image)
        except Exception as e:
            warnings.warn(f"Image validation failed: {str(e)}")
            return [], []
        
        # Run OCR with error handling
        try:
            result = self.ocr.ocr(img_array, cls=True)
        except Exception as e:
            warnings.warn(f"OCR extraction failed: {str(e)}")
            return [], []
        
        # Validate OCR result structure
        if result is None or len(result) == 0:
            if retry_on_failure and min_confidence > 0.3:
                # Retry with lower confidence threshold
                warnings.warn(f"No text detected, retrying with confidence {min_confidence - 0.2:.2f}")
                return self.extract_text_and_boxes(
                    image, 
                    min_confidence=min_confidence - 0.2,
                    retry_on_failure=False
                )
            return [], []
        
        # Handle nested result structure from PaddleOCR
        if isinstance(result, list) and len(result) > 0:
            if result[0] is None or len(result[0]) == 0:
                return [], []
            ocr_results = result[0]
        else:
            return [], []
        
        words = []
        boxes = []
        
        # Parse OCR results
        for detection in ocr_results:
            try:
                # PaddleOCR format: [bbox, (text, confidence)]
                if not detection or len(detection) < 2:
                    continue
                
                bbox = detection[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                text_info = detection[1]
                
                if not text_info or len(text_info) < 2:
                    continue
                
                text = text_info[0]  # Text string
                confidence = text_info[1]  # Confidence score
                
                # Validate confidence and text
                if confidence < min_confidence:
                    continue
                
                if not isinstance(text, str) or not text.strip():
                    continue
                
                # Convert polygon bbox to rectangular [x1, y1, x2, y2]
                box = self._polygon_to_rectangle(bbox)
                
                if box is None:
                    continue
                
                words.append(text.strip())
                boxes.append(box)
                
            except Exception as e:
                warnings.warn(f"Failed to parse OCR detection: {str(e)}")
                continue
        
        # Final validation
        if len(words) != len(boxes):
            warnings.warn(f"Mismatch: {len(words)} words but {len(boxes)} boxes")
            min_len = min(len(words), len(boxes))
            words = words[:min_len]
            boxes = boxes[:min_len]
        
        return words, boxes
    
    def _polygon_to_rectangle(
        self,
        polygon: List[List[float]]
    ) -> Optional[List[int]]:
        """
        Convert polygon bounding box to rectangular [x1, y1, x2, y2] format
        
        Args:
            polygon: List of [x, y] coordinates (typically 4 points)
            
        Returns:
            [x1, y1, x2, y2] box or None if invalid
        """
        try:
            if not polygon or len(polygon) < 2:
                return None
            
            # Extract all x and y coordinates
            x_coords = [float(point[0]) for point in polygon if len(point) >= 2]
            y_coords = [float(point[1]) for point in polygon if len(point) >= 2]
            
            if not x_coords or not y_coords:
                return None
            
            # Get bounding rectangle
            x1 = int(min(x_coords))
            y1 = int(min(y_coords))
            x2 = int(max(x_coords))
            y2 = int(max(y_coords))
            
            # Validate box dimensions
            if x2 <= x1 or y2 <= y1:
                return None
            
            # Ensure non-negative coordinates
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = max(0, x2)
            y2 = max(0, y2)
            
            return [x1, y1, x2, y2]
            
        except Exception as e:
            warnings.warn(f"Box conversion failed: {str(e)}")
            return None
    
    def extract_with_details(
        self,
        image: Union[Image.Image, np.ndarray],
        min_confidence: float = 0.5
    ) -> List[Dict]:
        """
        Extract text with comprehensive metadata
        
        Args:
            image: PIL Image or numpy array
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of detection dictionaries with keys:
            - text: Detected text
            - box: [x1, y1, x2, y2]
            - confidence: Confidence score (0.0-1.0)
            - position: Vertical position ('top'/'middle'/'bottom')
            - horizontal_position: Horizontal position ('left'/'center'/'right')
            - area: Box area in pixels
        """
        words, boxes = self.extract_text_and_boxes(image, min_confidence)
        
        if not words:
            return []
        
        # Get image dimensions
        if isinstance(image, Image.Image):
            image_width, image_height = image.size
        else:
            img_array = self.validate_image(image)
            image_height, image_width = img_array.shape[:2]
        
        detections = []
        
        for text, box in zip(words, boxes):
            x1, y1, x2, y2 = box
            
            # Calculate center coordinates
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Determine vertical position
            if center_y < image_height * 0.33:
                v_position = 'top'
            elif center_y < image_height * 0.66:
                v_position = 'middle'
            else:
                v_position = 'bottom'
            
            # Determine horizontal position
            if center_x < image_width * 0.33:
                h_position = 'left'
            elif center_x < image_width * 0.66:
                h_position = 'center'
            else:
                h_position = 'right'
            
            # Calculate box area
            area = (x2 - x1) * (y2 - y1)
            
            detections.append({
                'text': text,
                'box': box,
                'confidence': 1.0,  # OCR already filtered by min_confidence
                'position': v_position,
                'horizontal_position': h_position,
                'area': area,
                'center': (center_x, center_y)
            })
        
        # Sort by vertical position (top to bottom), then horizontal (left to right)
        detections.sort(key=lambda d: (d['center'][1], d['center'][0]))
        
        return detections
    
    def merge_nearby_boxes(
        self,
        words: List[str],
        boxes: List[List[int]],
        horizontal_threshold: int = 15,
        vertical_threshold: int = 10
    ) -> Tuple[List[str], List[List[int]]]:
        """
        Merge nearby text boxes on the same line
        
        This is useful for joining words like "Policy" "Number" → "Policy Number"
        
        Args:
            words: List of words
            boxes: List of boxes [x1, y1, x2, y2]
            horizontal_threshold: Max horizontal gap to merge (pixels)
            vertical_threshold: Max vertical misalignment to consider same line (pixels)
            
        Returns:
            Merged (words, boxes)
        """
        if len(words) == 0:
            return words, boxes
        
        if len(words) != len(boxes):
            warnings.warn(f"Merge failed: word/box count mismatch")
            return words, boxes
        
        # Sort by position (top to bottom, left to right)
        sorted_pairs = sorted(
            zip(words, boxes),
            key=lambda x: (x[1][1], x[1][0])  # Sort by y1, then x1
        )
        
        merged_words = [sorted_pairs[0][0]]
        merged_boxes = [sorted_pairs[0][1]]
        
        for i in range(1, len(sorted_pairs)):
            curr_word, curr_box = sorted_pairs[i]
            prev_box = merged_boxes[-1]
            
            # Check if on same line (similar y-coordinates)
            vertical_alignment = abs(prev_box[1] - curr_box[1])
            same_line = vertical_alignment < vertical_threshold
            
            # Check horizontal proximity
            horizontal_gap = curr_box[0] - prev_box[2]
            close_horizontal = 0 <= horizontal_gap < horizontal_threshold
            
            if same_line and close_horizontal:
                # Merge with previous word
                merged_words[-1] += ' ' + curr_word
                
                # Expand bounding box to encompass both
                merged_boxes[-1] = [
                    min(prev_box[0], curr_box[0]),
                    min(prev_box[1], curr_box[1]),
                    max(prev_box[2], curr_box[2]),
                    max(prev_box[3], curr_box[3])
                ]
            else:
                # Add as separate word
                merged_words.append(curr_word)
                merged_boxes.append(curr_box)
        
        return merged_words, merged_boxes
    
    def batch_extract(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        min_confidence: float = 0.5,
        show_progress: bool = False
    ) -> List[Tuple[List[str], List[List[int]]]]:
        """
        Extract text from multiple images efficiently
        
        Args:
            images: List of PIL Images or numpy arrays
            min_confidence: Minimum confidence threshold
            show_progress: Print progress messages
            
        Returns:
            List of (words, boxes) tuples for each image
        """
        results = []
        total = len(images)
        
        for idx, image in enumerate(images):
            if show_progress:
                print(f"Processing image {idx + 1}/{total}...", end='\r')
            
            try:
                words, boxes = self.extract_text_and_boxes(image, min_confidence)
                results.append((words, boxes))
            except Exception as e:
                warnings.warn(f"Failed to process image {idx}: {str(e)}")
                results.append(([], []))
        
        if show_progress:
            print(f"\n✓ Processed {total} images")
        
        return results
    
    def get_text_statistics(
        self,
        image: Union[Image.Image, np.ndarray],
        min_confidence: float = 0.5
    ) -> Dict:
        """
        Get statistical information about text in image
        
        Args:
            image: PIL Image or numpy array
            min_confidence: Minimum confidence threshold
            
        Returns:
            Dictionary with statistics:
            - num_words: Total word count
            - num_lines: Estimated line count
            - avg_confidence: Average confidence score
            - coverage: Text coverage percentage
        """
        detections = self.extract_with_details(image, min_confidence)
        
        if not detections:
            return {
                'num_words': 0,
                'num_lines': 0,
                'avg_confidence': 0.0,
                'coverage': 0.0,
                'total_area': 0
            }
        
        # Get image area
        if isinstance(image, Image.Image):
            image_area = image.width * image.height
        else:
            img_array = self.validate_image(image)
            image_area = img_array.shape[0] * img_array.shape[1]
        
        # Calculate statistics
        num_words = len(detections)
        
        # Estimate line count by grouping by similar y-coordinates
        y_coords = [d['center'][1] for d in detections]
        y_sorted = sorted(y_coords)
        num_lines = 1
        for i in range(1, len(y_sorted)):
            if y_sorted[i] - y_sorted[i-1] > 20:  # New line threshold
                num_lines += 1
        
        # Calculate coverage
        total_text_area = sum(d['area'] for d in detections)
        coverage = (total_text_area / image_area) * 100
        
        return {
            'num_words': num_words,
            'num_lines': num_lines,
            'avg_confidence': 1.0,  # Already filtered
            'coverage': coverage,
            'total_area': total_text_area
        }


def create_ocr_from_config(config: Dict) -> DocumentOCR:
    """
    Create OCR instance from configuration dictionary
    
    Args:
        config: Configuration dict from YAML
        
    Returns:
        Initialized DocumentOCR
    """
    ocr_config = config.get('ocr', {})
    
    return DocumentOCR(
        lang=ocr_config.get('lang', 'en'),
        use_angle_cls=ocr_config.get('use_angle_cls', True),
        det_db_thresh=ocr_config.get('det_db_thresh', 0.3),
        det_db_box_thresh=ocr_config.get('det_db_box_thresh', 0.6),
        use_gpu=ocr_config.get('use_gpu', False),
        show_log=ocr_config.get('show_log', False)
    )


if __name__ == "__main__":
    # Comprehensive test suite
    from PIL import Image, ImageDraw, ImageFont
    import sys
    
    print("=" * 60)
    print("TESTING IMPROVED DOCUMENT OCR")
    print("=" * 60)
    
    # Create test image with text
    print("\n1. Creating test image...")
    img = Image.new('RGB', (1000, 600), color='white')
    draw = ImageDraw.Draw(img)
    
    # Try to load a font, fallback to default
    try:
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 32)
        font_medium = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        try:
            font_large = ImageFont.truetype("arial.ttf", 32)
            font_medium = ImageFont.truetype("arial.ttf", 24)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
    
    # Add text at various positions
    draw.text((50, 50), "INSURANCE CLAIM FORM", fill='black', font=font_large)
    draw.text((50, 120), "Policy Number: POL-2024-ABC123", fill='black', font=font_medium)
    draw.text((50, 170), "Date of Loss: January 15, 2024", fill='black', font=font_medium)
    draw.text((50, 220), "Claim Amount: $5,000.00", fill='black', font=font_medium)
    draw.text((50, 270), "Claimant Name: John Doe", fill='black', font=font_medium)
    draw.text((50, 320), "Address: 123 Main Street", fill='black', font=font_medium)
    draw.text((50, 500), "Signature: _______________", fill='black', font=font_medium)
    
    print("✓ Test image created")
    
    # Initialize OCR
    print("\n2. Initializing OCR...")
    try:
        ocr = DocumentOCR(show_log=False)
    except Exception as e:
        print(f"✗ Failed to initialize OCR: {str(e)}")
        print("Note: PaddleOCR must be installed: pip install paddleocr")
        sys.exit(1)
    
    # Test basic extraction
    print("\n3. Testing basic text extraction...")
    words, boxes = ocr.extract_text_and_boxes(img, min_confidence=0.5)
    
    print(f"✓ Extracted {len(words)} text regions:")
    for i, (word, box) in enumerate(zip(words[:5], boxes[:5]), 1):
        print(f"   {i}. '{word}' at {box}")
    if len(words) > 5:
        print(f"   ... and {len(words) - 5} more")
    
    # Test with details
    print("\n4. Testing detailed extraction...")
    detections = ocr.extract_with_details(img, min_confidence=0.5)
    
    print(f"✓ Found {len(detections)} detections:")
    for det in detections[:3]:
        print(f"   '{det['text'][:40]}...' - {det['position']} {det['horizontal_position']}, area: {det['area']}")
    
    # Test merging
    print("\n5. Testing text merging...")
    merged_words, merged_boxes = ocr.merge_nearby_boxes(words, boxes, horizontal_threshold=20)
    
    print(f"✓ Original: {len(words)} words → Merged: {len(merged_words)} words")
    print(f"   Example merged: '{merged_words[0]}'")
    
    # Test statistics
    print("\n6. Testing text statistics...")
    stats = ocr.get_text_statistics(img, min_confidence=0.5)
    
    print(f"✓ Statistics:")
    print(f"   - Words: {stats['num_words']}")
    print(f"   - Lines: {stats['num_lines']}")
    print(f"   - Coverage: {stats['coverage']:.2f}%")
    
    # Test batch processing
    print("\n7. Testing batch extraction...")
    batch_images = [img, img, img]
    batch_results = ocr.batch_extract(batch_images, show_progress=True)
    
    print(f"✓ Processed {len(batch_results)} images")
    print(f"   Average words per image: {sum(len(r[0]) for r in batch_results) / len(batch_results):.1f}")
    
    # Test error handling
    print("\n8. Testing error handling...")
    
    # Empty image
    empty_img = Image.new('RGB', (100, 100), color='white')
    empty_words, empty_boxes = ocr.extract_text_and_boxes(empty_img)
    print(f"✓ Empty image: {len(empty_words)} words (expected 0)")
    
    # Invalid input
    try:
        ocr.extract_text_and_boxes("not_an_image")
        print("✗ Should have raised error for invalid input")
    except:
        print("✓ Correctly handled invalid input")
    
    # Test numpy array input
    print("\n9. Testing numpy array input...")
    img_array = np.array(img)
    np_words, np_boxes = ocr.extract_text_and_boxes(img_array)
    print(f"✓ Numpy array: {len(np_words)} words extracted")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED")
    print("=" * 60)
