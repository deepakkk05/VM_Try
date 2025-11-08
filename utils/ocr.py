"""
OCR Utilities using PaddleOCR
Text extraction and bounding box detection
"""

from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple


class DocumentOCR:
    """
    Wrapper for PaddleOCR with document-specific optimizations
    """
    
    def __init__(
        self,
        lang: str = 'en',
        use_angle_cls: bool = True,
        det_db_thresh: float = 0.3,
        det_db_box_thresh: float = 0.6,
        use_gpu: bool = False
    ):
        """
        Initialize PaddleOCR
        
        Args:
            lang: Language code
            use_angle_cls: Use angle classification
            det_db_thresh: Detection threshold
            det_db_box_thresh: Box threshold
            use_gpu: Whether to use GPU
        """
        self.ocr = PaddleOCR(
            use_angle_cls=use_angle_cls,
            lang=lang,
            det_db_thresh=det_db_thresh,
            det_db_box_thresh=det_db_box_thresh
           
            
        )
        print(f"✓ PaddleOCR initialized (lang={lang})")
    
    def extract_text_and_boxes(
        self,
        image: Image.Image,
        min_confidence: float = 0.5
    ) -> Tuple[List[str], List[List[int]]]:
        """
        Extract text and bounding boxes from image
        
        Args:
            image: PIL Image
            min_confidence: Minimum confidence threshold
            
        Returns:
            Tuple of (words, boxes)
            - words: List of detected words
            - boxes: List of [x1, y1, x2, y2] coordinates
        """
        # Convert PIL to numpy
        img_array = np.array(image)
        
        # Run OCR
        result = self.ocr.ocr(img_array)
        
        if result is None or len(result) == 0 or result[0] is None:
            return [], []
        
        words = []
        boxes = []
        
        # Parse results
        for line in result[0]:
            bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            text = line[1][0]  # Text string
            confidence = line[1][1]  # Confidence score
            
            if confidence >= min_confidence and text.strip():
                # Convert bbox to [x1, y1, x2, y2] format
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                
                box = [
                    int(min(x_coords)),
                    int(min(y_coords)),
                    int(max(x_coords)),
                    int(max(y_coords))
                ]
                
                words.append(text.strip())
                boxes.append(box)
        
        return words, boxes
    
    def extract_with_details(
        self,
        image: Image.Image,
        min_confidence: float = 0.5
    ) -> List[Dict]:
        """
        Extract text with detailed information
        
        Args:
            image: PIL Image
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of detection dictionaries with keys:
            - text: Detected text
            - box: [x1, y1, x2, y2]
            - confidence: Confidence score
            - position: Relative position (top/middle/bottom)
        """
        img_array = np.array(image)
        result = self.ocr.ocr(img_array, cls=True)
        
        if result is None or len(result) == 0 or result[0] is None:
            return []
        
        detections = []
        image_height = image.height
        
        for line in result[0]:
            bbox = line[0]
            text = line[1][0]
            confidence = line[1][1]
            
            if confidence >= min_confidence and text.strip():
                # Convert bbox
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                
                box = [
                    int(min(x_coords)),
                    int(min(y_coords)),
                    int(max(x_coords)),
                    int(max(y_coords))
                ]
                
                # Determine vertical position
                center_y = (box[1] + box[3]) / 2
                if center_y < image_height * 0.33:
                    position = 'top'
                elif center_y < image_height * 0.66:
                    position = 'middle'
                else:
                    position = 'bottom'
                
                detections.append({
                    'text': text.strip(),
                    'box': box,
                    'confidence': float(confidence),
                    'position': position
                })
        
        return detections
    
    def merge_nearby_boxes(
        self,
        words: List[str],
        boxes: List[List[int]],
        distance_threshold: int = 10
    ) -> Tuple[List[str], List[List[int]]]:
        """
        Merge nearby text boxes (e.g., "Policy" "Number" → "Policy Number")
        
        Args:
            words: List of words
            boxes: List of boxes
            distance_threshold: Maximum horizontal distance to merge
            
        Returns:
            Merged words and boxes
        """
        if len(words) == 0:
            return words, boxes
        
        merged_words = [words[0]]
        merged_boxes = [boxes[0]]
        
        for i in range(1, len(words)):
            prev_box = merged_boxes[-1]
            curr_box = boxes[i]
            
            # Check if boxes are on same line and close horizontally
            same_line = abs(prev_box[1] - curr_box[1]) < 10  # Similar y1
            close_horizontal = curr_box[0] - prev_box[2] < distance_threshold
            
            if same_line and close_horizontal:
                # Merge with previous
                merged_words[-1] += ' ' + words[i]
                merged_boxes[-1] = [
                    prev_box[0],
                    min(prev_box[1], curr_box[1]),
                    curr_box[2],
                    max(prev_box[3], curr_box[3])
                ]
            else:
                # Add as new box
                merged_words.append(words[i])
                merged_boxes.append(curr_box)
        
        return merged_words, merged_boxes
    
    def batch_extract(
        self,
        images: List[Image.Image],
        min_confidence: float = 0.5
    ) -> List[Tuple[List[str], List[List[int]]]]:
        """
        Extract text from multiple images
        
        Args:
            images: List of PIL Images
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of (words, boxes) tuples
        """
        results = []
        for image in images:
            words, boxes = self.extract_text_and_boxes(image, min_confidence)
            results.append((words, boxes))
        return results


if __name__ == "__main__":
    # Test OCR
    from PIL import Image, ImageDraw, ImageFont
    
    # Create test image with text
    img = Image.new('RGB', (800, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    draw.text((50, 50), "Policy Number: ABC123", fill='black', font=font)
    draw.text((50, 100), "Date of Loss: 01/15/2024", fill='black', font=font)
    draw.text((50, 150), "Claim Amount: $5,000", fill='black', font=font)
    
    # Initialize OCR
    ocr = DocumentOCR()
    
    # Extract text
    words, boxes = ocr.extract_text_and_boxes(img)
    
    print(f"Extracted {len(words)} text regions:")
    for word, box in zip(words, boxes):
        print(f"  '{word}' at {box}")
    
    # Test with details
    detections = ocr.extract_with_details(img)
    print(f"\nDetailed extraction:")
    for det in detections:
        print(f"  '{det['text']}' (confidence: {det['confidence']:.2f}, position: {det['position']})")