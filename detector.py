import cv2
import numpy as np
import os
import glob

def check_burrs(contour, cx, cy, ideal_r, tolerance=5.0):
    """
    检测毛刺: 计算轮廓点到圆心的距离，与理想半径对比。
    """
    defects = []
    # 采样轮廓点以提高速度（可选，视性能而定，这里全检）
    for point in contour:
        px, py = point[0]
        dist = np.sqrt((px - cx)**2 + (py - cy)**2)
        # 偏差绝对值超过容忍度
        if abs(dist - ideal_r) > tolerance:
            # 记录异常点和偏差值
            defects.append(((px, py), dist - ideal_r))
    return defects

def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def imwrite_unicode(path, img):
    cv2.imencode('.jpg', img)[1].tofile(path)

def inspect_ring_product(image_path, output_dir=None):
    filename = os.path.basename(image_path)
    # 1. 读取图片
    img = imread_unicode(image_path)
    if img is None:
        print(f"Error: {filename} not found or cannot be read.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. 预处理：二值化
    # 使用 Otsu 自动阈值，假设背景白环黑
    # 我们的目标是提取黑色的圆环，THRESH_BINARY_INV 会把黑色变白(前景)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # 过滤掉噪点小轮廓，只保留主要结构
    min_area = 1000 # 根据图片分辨率调整
    
    # 增加圆度过滤: Area / (pi * r^2) 应接近 1 (或至少 > 0.5)
    # 对于环形的“外边界”和“内边界”，它们本身不仅是圆，而且是填充的圆(findContours获取的是边界，计算Area是内部面积)
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area: continue
        
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        circle_area = np.pi * (r ** 2)
        if circle_area == 0: continue
        
        ratio = area / circle_area
        # 允许一定变形，但排除长条形噪点 (ratio通常很小)
        if ratio > 0.6: 
            valid_contours.append(cnt)

    # 按面积排序，取最大的两个轮廓（外圆和内圆）
    valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)
    
    if len(valid_contours) < 2:
        print(f"[{filename}] 未检测到完整的圆环结构 (Found {len(valid_contours)} circular contours)")
        if output_dir:
             # Save debug image
            debug_path = os.path.join(output_dir, "debug_" + filename)
            # Draw valid contours to help debug
            dbg_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(dbg_img, valid_contours, -1, (0, 255, 0), 2)
            imwrite_unicode(debug_path, dbg_img)
        return

    # 通常最大的是外环的外边缘，第二大的是外环的内边缘（因为是黑环，中间是白的）
    # 但是如果是实心黑环中间有白洞，最大的轮廓是外边缘，里面的孔是子轮廓。
    # 这里我们假设是典型的 washer 形状（一个黑色圆环）。
    # outer_cnt 应该是外径，inner_cnt 应该是内径。
    outer_cnt = valid_contours[0]
    inner_cnt = valid_contours[1]

    # ---------------------------
    # 检测项 1: 同心度 (Concentricity)
    # ---------------------------
    (x1, y1), r1 = cv2.minEnclosingCircle(outer_cnt)
    (x2, y2), r2 = cv2.minEnclosingCircle(inner_cnt)
    
    center1 = (int(x1), int(y1))
    center2 = (int(x2), int(y2))
    
    # 计算圆心距
    concentricity_offset = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    # ---------------------------
    # 检测项 2: 毛刺检测 (Burr Detection)
    # ---------------------------
    # 设置容忍度，像素单位
    # 这里稍微放宽一点，避免离散化误差误报
    burr_tolerance = 4.0 # 毛刺判定阈值
    
    outer_defects = check_burrs(outer_cnt, x1, y1, r1, burr_tolerance)
    inner_defects = check_burrs(inner_cnt, x2, y2, r2, burr_tolerance)
    
    has_defects = False
    status_msg = "OK"
    
    # 判定标准 (根据需求调整)
    MAX_CONCENTRICITY_OFFSET = 2.0 # pixels，同心度判定阈值 
    MIN_BURR_COUNT = 1 # 判定为“有毛刺”之前，必须检测到的异常像素点的最少个数。
    
    if concentricity_offset > MAX_CONCENTRICITY_OFFSET:
        has_defects = True
        status_msg = f"NG: Concentricity {concentricity_offset:.2f}"
    
    if len(outer_defects) > MIN_BURR_COUNT or len(inner_defects) > MIN_BURR_COUNT:
        if not has_defects: status_msg = ""
        has_defects = True
        status_msg += f" NG: Burrs (Out:{len(outer_defects)} In:{len(inner_defects)})"

    print(f"[{filename}] {status_msg}")

    # ---------------------------
    # 结果可视化绘制
    # ---------------------------
    if output_dir:
        result_img = img.copy()
        
        # 绘制拟合的完美圆 (黄色)
        cv2.circle(result_img, center1, int(r1), (0, 255, 255), 1)
        cv2.circle(result_img, center2, int(r2), (0, 255, 255), 1)
        
        # 绘制圆心和连线
        cv2.circle(result_img, center1, 4, (0, 0, 255), -1) # 外圆心红点
        cv2.circle(result_img, center2, 4, (0, 255, 0), -1) # 内圆心绿点
        cv2.line(result_img, center1, center2, (255, 0, 0), 2) # 连线
        
        # 标记毛刺 (红色)
        for (px, py), diff in outer_defects + inner_defects:
            cv2.circle(result_img, (px, py), 2, (0, 0, 255), -1)

        # 绘制文字结果
        color = (0, 0, 255) if has_defects else (0, 255, 0)
        cv2.putText(result_img, status_msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(result_img, f"Offset: {concentricity_offset:.2f}px", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

        output_path = os.path.join(output_dir, "res_" + os.path.splitext(filename)[0] + ".jpg")
        imwrite_unicode(output_path, result_img)


def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义输入目录
    good_dir = os.path.join(root_dir, "2025_12_30无瑕疵")
    bad_dir = os.path.join(root_dir, "2025_12_30瑕疵")
    
    # 定义输出目录
    output_dir = os.path.join(root_dir, "results")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # 获取所有图片文件
    good_images = glob.glob(os.path.join(good_dir, "*.bmp"))
    bad_images = glob.glob(os.path.join(bad_dir, "*.bmp"))
    
    print(f"Found {len(good_images)} good images, {len(bad_images)} bad images.")
    
    print("--- Processing Good Images ---")
    for img_path in good_images:
        inspect_ring_product(img_path, output_dir)
        
    print("\n--- Processing Bad Images ---")
    for img_path in bad_images:
        inspect_ring_product(img_path, output_dir)
        
    print(f"\nProcessing complete. Check results in {output_dir}")

if __name__ == "__main__":
    main()