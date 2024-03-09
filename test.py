import cv2

# 初始化摄像头
cap = cv2.VideoCapture(0) # 0通常是默认摄像头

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

    # 显示结果帧
    cv2.imshow('frame', frame)
    
    # 按下'q'键退出循环
    if cv2.waitKey(1) == ord('q'):
        break

# 释放摄像头和关闭所有窗口
cap.release()
cv2.destroyAllWindows()
