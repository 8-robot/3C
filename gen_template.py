import cv2
import numpy as np
import os

def create_3c_logo(output_path):
    width, height = 200, 160
    # Create white canvas
    img = np.ones((height, width), dtype=np.uint8) * 255
    
    # Draw oval
    center = (width // 2, height // 2)
    axes = (80, 50)
    cv2.ellipse(img, center, axes, 0, 0, 360, 0, 5)
    
    # Draw CCC text
    font = cv2.FONT_HERSHEY_DUPLEX
    text = "CCC"
    font_scale = 1.5
    thickness = 3
    
    # Get text size to center it
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    text_x = center[0] - text_width // 2
    text_y = center[1] + text_height // 2
    
    cv2.putText(img, text, (text_x, text_y), font, font_scale, 0, thickness)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)
    print(f"Template saved to {output_path}")

if __name__ == "__main__":
    create_3c_logo("algorithm/assets/3c_template.png")
