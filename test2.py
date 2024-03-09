import cv2

# 初始化摄像头
cap = cv2.VideoCapture(0)  # 0通常是默认摄像头

# 检查摄像头是否成功开启
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    # 捕获摄像头的一帧
    ret, frame = cap.read()

    # 如果正确读取帧，ret为True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    # 对原始彩色图像应用高斯模糊
    blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)
    
    # 对模糊后的图像进行轻微膨胀操作，尝试增强色块间的边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated_frame = cv2.dilate(blurred_frame, kernel, iterations=1)

    # 在膨胀后的图像上进行边缘检测
    edges = cv2.Canny(dilated_frame, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:  # 检查是否为四边形
            (x, y, w, h) = cv2.boundingRect(approx)
            aspectRatio = float(w) / h
            if 0.9 <= aspectRatio <= 1.1:  # 宽高比接近1:1
                # 这里处理检测到的正方形轮廓
                cv2.drawContours(frame, [approx], 0, (0, 255, 0), 3)  # 举例：在原图上绘制轮廓

    # 显示原始结果帧
    cv2.imshow('Original frame', frame)
    
    # 显示高斯模糊后的图像
    cv2.imshow('Blurred frame', blurred_frame)
    
    # 显示膨胀后的图像
    cv2.imshow('Dilated frame', dilated_frame)
    
    # 显示边缘检测的结果
    cv2.imshow('Edges', edges)

    
    # 按下'q'键退出循环
    if cv2.waitKey(1) == ord('q'):
        break

# 释放摄像头和关闭所有窗口
cap.release()
cv2.destroyAllWindows()
