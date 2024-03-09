import cv2
import numpy as np

def draw_guide_box(frame, box_size, box_position):
    """
    在图像中绘制一个指导框
    """
    x, y = box_position
    cv2.rectangle(frame, (x, y), (x + box_size, y + box_size), (0, 255, 0), 2)

def process_and_draw_cube_contours(frame, box_position, box_size):
    """
    处理指导框内的图像，检测魔方轮廓并绘制
    """
    x, y = box_position
    guild_box_border = 2
    box_area = frame[y+guild_box_border:y + box_size -guild_box_border , x+guild_box_border:x + box_size - guild_box_border]
    # 图像预处理
    # img = cv2.medianBlur(img, 9)
    gray = cv2.cvtColor(box_area, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # edges = cv2.Canny(blurred, 30, 60)
    edges = cv2.Canny(blurred, 15, 30)
    cv2.imshow('Edges', edges)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dilated = cv2.dilate(edges, kernel)
    

    # 显示膨胀后的图像
    cv2.imshow('Dilated Edges', dilated)
    edge = cv2.Canny(dilated,30,60)
    cv2.imshow('second edges',edge)

    # 轮廓检测
    contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        cv2.drawContours(edges,contour,-1,(255,0,0),4)
        perimeter = cv2.arcLength(contour,True)
        approx = cv2.approxPolyDP(contour,0.02*perimeter,True)
        CornerNum = len(approx)
        x,y,w,h = cv2.boundingRect(approx)
        cv2.rectangle(contour,(x,y),(x+w,y+h),(0,0,255),2)
# 初始化摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

box_size = 200  # 指导框大小
box_position = (100, 100)  # 指导框位置

while True:
    ret, frame = cap.read()
    if not ret:
        break

    draw_guide_box(frame, box_size, box_position)
    process_and_draw_cube_contours(frame, box_position, box_size)

    cv2.imshow('Cube Detection', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
