import cv2
import numpy as np
import os

def create_test_image(output_path):
    width, height = 600, 400
    # Create dark gray canvas
    img = np.ones((height, width, 3), dtype=np.uint8) * 50
    
    # Draw a powerbank-like rectangle
    cv2.rectangle(img, (100, 50), (500, 350), (200, 200, 200), -1)
    
    # Draw 3C Logo Outline
    cv2.ellipse(img, (200, 100), (40, 25), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(img, "CCC", (170, 110), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2)
    
    # Draw Capacity Text (GLM-OCR should read this)
    cv2.putText(img, "Capacity / 容量", (150, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "10000mAh", (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    cv2.putText(img, "Input: 5V/2A", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "Output: 5V/3A", (150, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Noise/Glare simulation
    cv2.circle(img, (250, 150), 30, (255, 255, 255), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)
    print(f"Test image saved to {output_path}")

if __name__ == "__main__":
    create_test_image("test_powerbank.jpg")
