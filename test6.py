import cv2
import numpy as np

def draw_guide_box(frame, box_size, box_position):
    """
    在图像中绘制一个指导框
    """
    x, y = box_position
    cv2.rectangle(frame, (x, y), (x + box_size, y + box_size), (0, 255, 0), 2)

def find_cube_contours(frame, box_position, box_size):
    """
    检测指导框内的魔方轮廓
    """
    x, y = box_position
    # 裁剪出指导框内的图像区域
    box_area = frame[y:y + box_size, x:x + box_size]
    
    # 转换为灰度图像并应用高斯模糊
    gray = cv2.cvtColor(box_area, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 边缘检测
    edges = cv2.Canny(blurred, 50, 150)
    
    # 查找轮廓
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 筛选出大致符合魔方大小的轮廓
    cube_contours = [cnt for cnt in contours if 1000 < cv2.contourArea(cnt) < (box_size ** 2 * 0.8)]
    
    # 将轮廓绘制回原始图像上
    for cnt in cube_contours:
        # 调整轮廓坐标，以匹配原始图像的位置
        adjusted_cnt = cnt + [x, y]
        cv2.drawContours(frame, [adjusted_cnt], -1, (0, 0, 255), 2)

# 初始化摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

box_size = 200  # 指导框的大小
box_position = (100, 100)  # 指导框的位置

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 绘制指导框
    draw_guide_box(frame, box_size, box_position)
    
    # 检测并处理指导框内的魔方区域
    find_cube_contours(frame, box_position, box_size)

    # 显示处理后的帧
    cv2.imshow('Cube Detection', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
