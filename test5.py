import cv2
import numpy as np

# 初始化摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 转换颜色空间到HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 定义魔方颜色的HSV范围，这里以红色为例
    # 对于魔方的其他颜色，需要添加相应的颜色范围并进行合并
    lower_red = np.array([0, 120, 70])
    upper_red = np.array([10, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red, upper_red)

    # 形态学操作
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask_red, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 轮廓检测
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 轮廓筛选与绘制
    for contour in contours:
        if cv2.contourArea(contour) > 1000:  # 根据实际情况调整面积阈值
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 3)

    cv2.imshow('Frame with Cube Detection', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
