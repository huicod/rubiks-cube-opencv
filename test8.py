import cv2
import numpy as np
def bgr_to_hsv(bgr):
    bgr = np.uint8([[bgr]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return hsv[0][0]
colors = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "white": (255, 255, 255),
    "orange": (0, 165, 255),
    "yellow": (0, 255, 255),
    # "orange": (60, 110, 200),
    # "yellow": (100, 170, 190)
}
colors_hsv = {
    "red": bgr_to_hsv((0, 0, 255)),
    "green": bgr_to_hsv((0, 255, 0)),
    "blue": bgr_to_hsv((255, 0, 0)),
    "white": bgr_to_hsv((255, 255, 255)),
    "orange": bgr_to_hsv((0, 165, 255)),
    "yellow": bgr_to_hsv((0, 255, 255))
}
def angle(pt1, pt2, pt0):
    dx1 = pt1[0] - pt0[0]
    dy1 = pt1[1] - pt0[1]
    dx2 = pt2[0] - pt0[0]
    dy2 = pt2[1] - pt0[1]
    return (dx1*dx2 + dy1*dy2) / np.sqrt((dx1*dx1 + dy1*dy1)*(dx2*dx2 + dy2*dy2) + 1e-10)

def draw_guide_box(frame, box_size, box_position):
    """
    在图像中绘制一个指导框
    """
    x, y = box_position
    cv2.rectangle(frame, (x, y), (x + box_size, y + box_size), (0, 255, 0), 2)
def determine_closest_color_bgr(mean_val):


    min_distance = float('inf')  # 初始化最小距离为无穷大
    closest_color = None  # 初始化最接近的颜色为None

    # for color_name, rgb_value in colors.items():
    for color_name, rgb_value in colors.items():
        # distance = np.sqrt((mean_val[0] - rgb_value[0]) ** 2 + 
        #                    (mean_val[1] - rgb_value[1]) ** 2 + 
        #                    (mean_val[2] - rgb_value[2]) ** 2)
        distance = np.sqrt(abs(mean_val[0] - rgb_value[0]) + 
                           abs(mean_val[1] - rgb_value[1]) + 
                           abs(mean_val[2] - rgb_value[2]) )       
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name
    return closest_color

def determine_closest_color_hsv(mean_val):
    min_distance = float('inf')  # 初始化最小距离为无穷大
    closest_color = None  # 初始化最接近的颜色为None
    mean_val_hsv = bgr_to_hsv(mean_val)
    for color_name, hsv_value in colors_hsv.items():
        # 计算色调差异，考虑HSV环形特性
        h_diff = min(abs(mean_val_hsv[0] - hsv_value[0]), 360 - abs(mean_val_hsv[0] - hsv_value[0]))
        s_diff = abs(mean_val_hsv[1] - hsv_value[1])
        v_diff = abs(mean_val_hsv[2] - hsv_value[2])
        
        # 可以根据实际情况调整色调、饱和度和亮度的权重
        distance = h_diff**2 + (s_diff**2 + v_diff**2) * 0.1  # 给予色调更高的权重

        if distance < min_distance:
            min_distance = distance
            closest_color = color_name

    return closest_color

def find_color_of_squares(img, squares):
    img_copy = img.copy()
    colors_result = []
    for sq in squares:
        mask = np.zeros(img.shape[:2], dtype=np.uint8)  
        cv2.drawContours(mask, [sq], -1, 255, -1)

        cv2.imshow("mask",mask)
        # 计算掩码区域的颜色平均值
        mean_val = cv2.mean(img, mask=mask)
        # print(mean_val)
       
        closest_color = determine_closest_color_bgr(mean_val)
        print(closest_color)
        colors_result.append(closest_color)
        
        color_bgr = colors[closest_color]
        # 使用对应的颜色绘制轮廓
        cv2.drawContours(img_copy, [sq], 0, color_bgr, 3, cv2.LINE_AA)
        # cv2.drawContours(img_copy, [sq], 0, (0,255,0), 3, cv2.LINE_AA)
        cv2.putText(img_copy, closest_color, tuple(sq[0]), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return img_copy, colors_result
def process_and_draw_cube_contours(frame, box_position, box_size):
    squares = []
    """
    处理指导框内的图像，检测魔方轮廓并绘制
    """
    x, y = box_position
    guild_box_border = 2
    box_area = frame[y+guild_box_border:y + box_size -guild_box_border , x+guild_box_border:x + box_size - guild_box_border]
    # 图像预处理
    img = box_area

    cv2.imshow('img', img)
    # img = cv2.pyrDown(img)
    # img = cv2.pyrUp(img)
    # cv2.imshow('praymid', img)

    gray = cv2.cvtColor(box_area, cv2.COLOR_BGR2GRAY)
    cv2.imshow('gray', gray)

    # blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # edges = cv2.Canny(blurred, 30, 60)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(blurred, 15, 30)
    cv2.imshow('Edges', edges)


    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dilated = cv2.dilate(edges, kernel)
    cv2.imshow('Dilated Edges', dilated)
    edge = cv2.Canny(dilated,30,60)
    cv2.imshow('second edges',edge)
    edge = cv2.dilate(edge,None)
    cv2.imshow("test", edge)
    # 轮廓检测
    contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:

        cnt_len = cv2.arcLength(cnt, True)
        cnt = cv2.approxPolyDP(cnt, 0.1*cnt_len, True)

        # rect = cv2.minAreaRect(cnt)  # 获取最小外接矩形
        # box = cv2.boxPoints(rect)  # 获取矩形的四个角点
        # box = np.int0(box)  # 四舍五入到整数
        # cv2.drawContours(img, [box], 0, (0, 255, 0), 3)  # 绘制矩形
        if len(cnt) == 4 and cv2.contourArea(cnt) > 1000 and cv2.isContourConvex(cnt):

            cnt = cnt.reshape(-1, 2)
            max_cos = np.max([angle(cnt[i], cnt[(i+2) % 4], cnt[(i+1) % 4]) for i in range(4)])
            if max_cos < 0.4:
                squares.append(cnt)

        if len(squares) == 4:
            img_copy,color_result = find_color_of_squares(img, squares)  
            print(color_result)
            cv2.imshow("img_copy",img_copy)
        # else:
        #     for sq in squares:
        #         cv2.drawContours(img, [sq], 0, (0, 255, 0), 3, cv2.LINE_AA)  # 如果未找到四个色块，仍然绘制轮廓，但不执行颜色识别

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
