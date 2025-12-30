import cv2
import numpy as np
import os

def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def main():
    path = r"c:\Users\94044\OneDrive\MyProject\富都\圆环检测\2025_12_30无瑕疵\Image_20251230143419668.bmp"
    img = imread_unicode(path)
    if img is None:
        print("Failed to read image")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Total contours: {len(contours)}")
    
    # Sort by area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    for i, cnt in enumerate(contours[:5]):
        area = cv2.contourArea(cnt)
        (x, y), r = cv2.minEnclosingCircle(cnt)
        print(f"Contour {i}: Area={area:.2f}, Center=({x:.2f}, {y:.2f}), Radius={r:.2f}")

if __name__ == "__main__":
    main()
