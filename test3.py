import cv2

def draw_guide_box(frame, box_size, box_position):
    """
    在图像中绘制一个指导框
    """
    x, y = box_position
    cv2.rectangle(frame, (x, y), (x + box_size, y + box_size), (0, 255, 0), 3)

def is_cube_present(box_area):
    """
    检测指导框内是否有魔方存在
    """
    gray = cv2.cvtColor(box_area, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 1000:  # 根据实际情况调整面积阈值
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4:
                return True
    return False

# 初始化摄像头
cap = cv2.VideoCapture(0)

# 检查摄像头是否成功开启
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

    # 裁剪出指导框内的图像区域
    x, y = box_position
    box_area = frame[y:y + box_size, x:x + box_size]

    if is_cube_present(box_area):
        # 如果检测到魔方，则对指导框内的图像区域进行进一步处理
        # 这里可以添加绘制色块轮廓的代码
        print("Cube detected inside the guide box.")

    cv2.imshow('frame', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
