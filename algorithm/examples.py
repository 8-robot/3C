import cv2
import sys
import os
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithm.detector import PowerBankDetector

def demo_1_mock_detection():
    print("\n--- Demo 1: Mock Detection using Local Image ---")
    detector = PowerBankDetector()
    
    # Create a simple test image (simulated camera capture)
    test_img = cv2.imread(os.path.join(os.path.dirname(__file__), "assets", "3c_template.png"))
    # Add some text to test image to simulate numbers
    test_img = cv2.copyMakeBorder(test_img, 0, 100, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(test_img, "Capacity: 15000mAh", (10, test_img.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    result, vis_img = detector.process_image(test_img)
    
    print(f"3C Detected: {result['has_3c_logo']}")
    print(f"mAh Value: {result['mah_value']} mAh")
    print(f"Compliant: {result['is_compliant']}")
    print(f"Reasons: {result['non_compliant_reasons']}")
    
    cv2.imshow("Result", vis_img)
    print("Press any key to close image window and continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def demo_2_rule_update():
    print("\n--- Demo 2: Dynamic Rule Update ---")
    detector = PowerBankDetector()
    
    print("Original Rule: Max 20000mAh. Testing 25000mAh...")
    is_compliant, reasons = detector.engine.check(has_3c=True, mah_value=25000)
    print(f"Compliance status: {is_compliant} | Reasons: {reasons}")
    
    print("\nUpdating rule to Max 30000mAh...")
    detector.update_rules(mah_limit=30000, require_3c=True)
    
    is_compliant, reasons = detector.engine.check(has_3c=True, mah_value=25000)
    print(f"New compliance status: {is_compliant} | Reasons: {reasons}")

if __name__ == "__main__":
    print("Starting 3C Compliance Detector Examples...")
    demo_1_mock_detection()
    demo_2_rule_update()
