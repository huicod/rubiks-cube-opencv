import numpy as np
import cv2

def angle(pt1, pt2, pt0):
    dx1 = pt1[0] - pt0[0]
    dy1 = pt1[1] - pt0[1]
    dx2 = pt2[0] - pt0[0]
    dy2 = pt2[1] - pt0[1]
    return (dx1*dx2 + dy1*dy2) / np.sqrt((dx1*dx1 + dy1*dy1)*(dx2*dx2 + dy2*dy2) + 1e-10)

def find_squares(img):
    img = cv2.pyrDown(img)
    img = cv2.pyrUp(img)
    squares = []
    for gray in cv2.split(img):
        for thrs in range(0, 255, 55):
            if thrs == 0:
                bin = cv2.Canny(gray, 0, 50, apertureSize=5)
                bin = cv2.dilate(bin, None)
            else:
                _retval, bin = cv2.threshold(gray, thrs, 255, cv2.THRESH_BINARY)
            contours, _hierarchy = cv2.findContours(bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt_len = cv2.arcLength(cnt, True)
                cnt = cv2.approxPolyDP(cnt, 0.02*cnt_len, True)
                if len(cnt) == 4 and cv2.contourArea(cnt) > 1000 and cv2.isContourConvex(cnt):
                    cnt = cnt.reshape(-1, 2)
                    max_cos = np.max([angle(cnt[i], cnt[(i+1) % 4], cnt[(i+2) % 4]) for i in range(4)])
                    if max_cos < 0.3:
                        squares.append(cnt)
    return squares

def draw_squares(img, squares):
    cv2.drawContours(img, squares, -1, (0, 255, 0), 3)
    cv2.imshow('Square Detection Demo', img)

if __name__ == '__main__':
    images = ["2stickies.jpg", "manyStickies.jpg","easy.png"]
    for name in images:
        img = cv2.imread(name)
        if img is None:
            print(f"Couldn't load {name}")
            continue
        squares = find_squares(img)
        draw_squares(img, squares)
        ch = cv2.waitKey()
        if ch == 27:
            break
    cv2.destroyAllWindows()
