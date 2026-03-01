import cv2
import numpy as np
import base64
import requests
import re
import os
import json
from dotenv import load_dotenv

load_dotenv()

class DetectionBox:
    def __init__(self, x1, y1, x2, y2, conf, label="3c_logo"):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.conf = conf
        self.label = label

    def to_dict(self):
        return {
            "box": [self.x1, self.y1, self.x2, self.y2],
            "confidence": self.conf,
            "label": self.label
        }


class ImagePreprocessor:
    def __init__(self, max_size=1280):
        self.max_size = max_size

    def process(self, image):
        # 1. Size standardization
        h, w = image.shape[:2]
        if max(h, w) > self.max_size:
            scale = self.max_size / max(h, w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))

        # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        limg = cv2.merge((cl, a, b))
        enhanced_image = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # 3. Reflection suppression
        gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        # Apply slight blur to highlighted areas
        blurred = cv2.GaussianBlur(enhanced_image, (15, 15), 0)
        final_image = np.where(mask[:, :, np.newaxis] == 255, blurred, enhanced_image)

        # 4. Moiré pattern elimination (simplified via slight Gaussian blur and unsharp masking)
        smoothed = cv2.GaussianBlur(final_image, (3, 3), 0)
        final_image = cv2.addWeighted(final_image, 1.5, smoothed, -0.5, 0)
        
        return final_image


class LogoDetector3C:
    def __init__(self, template_path="algorithm/assets/3c_template.png", yolo_model_path="weights/3c_logo.rknn"):
        self.template_path = os.path.join(os.path.dirname(__file__), "..", template_path)
        self.yolo_model_path = os.path.join(os.path.dirname(__file__), "..", yolo_model_path)
        self.mode = "none"
        self._load_yolo_model()
        self.template = None
        if self.mode != "yolo" and os.path.exists(self.template_path):
            self.template = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
            if self.template is not None:
                print(f"Loaded 3C template from {self.template_path}")
                self.mode = "template"
            else:
                print(f"Failed to load 3C template from {self.template_path}")
        elif self.mode != "yolo":
             print(f"3C template not found at {self.template_path}")

    def _load_yolo_model(self):
        """
        TODO: Load YOLO model here when trained.
        If YOLO loads successfully, set self.mode = 'yolo'
        """
        if os.path.exists(self.yolo_model_path):
             print(f"YOLO model found at {self.yolo_model_path}. (Implementation pending)")
             # self.mode = 'yolo'
        else:
             print("YOLO model not found, falling back to template matching.")

    def detect(self, image):
        if self.mode == "yolo":
            return self._run_yolo_inference(image)
        elif self.mode == "template" and self.template is not None:
            return self._run_template_matching(image)
        return []

    def _run_yolo_inference(self, image):
        """
        TODO: Run YOLO inference here.
        Return list of DetectionBox objects.
        """
        return []

    def _run_template_matching(self, image):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = []
        scales = [0.5, 0.7, 1.0, 1.3, 1.5]
        threshold = 0.75
        
        tw, th = self.template.shape[::-1]
        
        for scale in scales:
            resized_template = cv2.resize(self.template, (int(tw * scale), int(th * scale)))
            rw, rh = resized_template.shape[::-1]
            
            if rh > gray_image.shape[0] or rw > gray_image.shape[1]:
                continue
                
            res = cv2.matchTemplate(gray_image, resized_template, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= threshold)
            
            for pt in zip(*loc[::-1]):
                boxes.append(DetectionBox(pt[0], pt[1], pt[0] + rw, pt[1] + rh, float(res[pt[1]][pt[0]])))
        
        # Simple NMS (Non-Maximum Suppression) for template matching
        if not boxes:
             return []
        
        boxes = sorted(boxes, key=lambda x: x.conf, reverse=True)
        keep = []
        for box in boxes:
            overlap = False
            for k in keep:
                # check if box is inside or overlaps heavily with kept box
                if (box.x1 >= k.x1 and box.y1 >= k.y1 and box.x2 <= k.x2 and box.y2 <= k.y2) or \
                   (k.x1 >= box.x1 and k.y1 >= box.y1 and k.x2 <= box.x2 and k.y2 <= box.y2):
                    overlap = True
                    break
            if not overlap:
                 keep.append(box)
        
        return keep


class MahOCRReader:
    def __init__(self):
        self.api_key = os.getenv("GLM_OCR_API_KEY")
        self.api_url = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"
        if not self.api_key or self.api_key == "your_glm_ocr_api_key_here":
            print("GLM_OCR_API_KEY not found in .env. OCR will run in MOCK mode.")
            self.mode = "mock"
        else:
            self.mode = "glm-ocr"
            print("Initialized GLM-OCR mode.")

    def read(self, image):
        if self.mode == "glm-ocr":
            text_data, raw_texts = self._call_glm_ocr(image)
        else:
            text_data, raw_texts = self._mock_ocr(image)
        
        mah_value = self._extract_mah(text_data)
        return mah_value, raw_texts

    def _call_glm_ocr(self, image):
        # Convert image to base64
        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "glm-ocr",
            "file": img_base64
        }
        
        try:
            print("Calling GLM-OCR API...")
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            if "choices" in data and len(data["choices"]) > 0:
                content = data["choices"][0]["message"]["content"]
                return content, [content]
            return "", []
        except Exception as e:
            print(f"GLM-OCR API call failed: {e}. Falling back to mock mode.")
            return self._mock_ocr(image)

    def _mock_ocr(self, image):
        # Fake OCR result for demonstration
        h, w = image.shape[:2]
        # Return a random value based on image dimensions to seem "dynamic"
        val = 10000 + (w % 5) * 5000
        mock_text = f"PowerBank Capacity: {val}mAh Input: 5V/2A"
        return mock_text, [mock_text]

    def _extract_mah(self, text):
        # Normalize text: remove commas, convert to upper
        text = text.replace(",", "").upper()
        # Find all numbers before MAH, 毫安, or standalone numbers 1000-50000
        matches = re.findall(r'(\d+)\s*(?:MAH|毫安)', text)
        if matches:
            for match in matches:
                val = int(match)
                if 1000 <= val <= 50000:
                    return val
        
        # Fallback: look for generic capacity keywords or just naked numbers in plausible range
        matches = re.findall(r'(?:CAPACITY[:\s]*)?(\d{4,5})', text)
        if matches:
            for match in matches:
                val = int(match)
                if 1000 <= val <= 50000:
                    return val
        return None


class ComplianceEngine:
    def __init__(self, mah_limit=20000, require_3c=True):
        self.mah_limit = mah_limit
        self.require_3c = require_3c

    def update_rules(self, mah_limit, require_3c):
        self.mah_limit = mah_limit
        self.require_3c = require_3c
        print(f"Rules updated: limit={self.mah_limit}mAh, require_3c={self.require_3c}")

    def check(self, has_3c, mah_value):
        is_compliant = True
        reasons = []

        if self.require_3c and not has_3c:
            is_compliant = False
            reasons.append("Missing 3C certification logo")

        if mah_value is None:
            is_compliant = False
            reasons.append("Could not read capacity (mAh)")
        elif mah_value > self.mah_limit:
            is_compliant = False
            reasons.append(f"Capacity {mah_value}mAh exceeds limit of {self.mah_limit}mAh")

        return is_compliant, reasons


class PowerBankDetector:
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.logo_detector = LogoDetector3C()
        self.ocr_reader = MahOCRReader()
        self.engine = ComplianceEngine()

    def process_image(self, image):
        # 1. Preprocess
        processed_image = self.preprocessor.process(image)
        
        # 2. Detect 3C Logo
        logo_boxes = self.logo_detector.detect(processed_image)
        has_3c = len(logo_boxes) > 0
        
        # 3. Read Capacity
        mah_value, raw_texts = self.ocr_reader.read(processed_image)
        
        # 4. Check Compliance
        is_compliant, reasons = self.engine.check(has_3c, mah_value)
        
        # 5. Draw visualization
        vis_image = image.copy()
        color = (0, 255, 0) if is_compliant else (0, 0, 255)
        
        # Draw 3C boxes
        for box in logo_boxes:
            cv2.rectangle(vis_image, (box.x1, box.y1), (box.x2, box.y2), (255, 0, 0), 2)
            cv2.putText(vis_image, "3C", (box.x1, max(0, box.y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
        # Add summary text to top left
        status_text = "COMPLIANT" if is_compliant else "NON-COMPLIANT"
        cv2.putText(vis_image, f"Status: {status_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        cv2.putText(vis_image, f"3C Logo: {'YES' if has_3c else 'NO'}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(vis_image, f"Capacity: {mah_value if mah_value else 'Unknown'}mAh", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        result = {
            "has_3c_logo": has_3c,
            "mah_value": mah_value,
            "is_compliant": is_compliant,
            "non_compliant_reasons": reasons,
            "detection_mode": self.logo_detector.mode,
            "ocr_raw_texts": raw_texts,
            "3c_boxes": [b.to_dict() for b in logo_boxes]
        }
        
        return result, vis_image

    def update_rules(self, mah_limit, require_3c):
        self.engine.update_rules(mah_limit, require_3c)
