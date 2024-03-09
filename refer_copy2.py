import cv2
import numpy as np

def angle(pt1, pt2, pt0):
    dx1 = pt1[0] - pt0[0]
    dy1 = pt1[1] - pt0[1]
    dx2 = pt2[0] - pt0[0]
    dy2 = pt2[1] - pt0[1]
    return (dx1*dx2 + dy1*dy2) / np.sqrt((dx1*dx1 + dy1*dy1)*(dx2*dx2 + dy2*dy2) + 1e-10)

def find_squares(img):
    squares = []
    img = cv2.medianBlur(img, 9)
    cv2.imshow("blur",img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # gray = np.zeros_like(img)
    
    for c in range(3):
        ch = [c, 0]
        cv2.mixChannels([img], [gray], ch)
        for l in range(N):
            if l == 0:
                # Use Canny instead of zero threshold level
                # gray = cv2.Canny(gray, 5, thresh, 7)
                gray = cv2.Canny(img, 20, thresh, 5)
                cv2.imshow("gray1",gray)
                # gray = cv2.Canny(gray, 20, 60, 5)
                # gray = cv2.Canny(gray, 20, 60, 5)
                gray = cv2.dilate(gray, None)
                cv2.imshow("gray",gray)
            else:
                ret, gray = cv2.threshold(gray, (l+1)*255/N, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(gray, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                cnt_len = cv2.arcLength(cnt, True)
                cnt = cv2.approxPolyDP(cnt, 0.02*cnt_len, True)
                if len(cnt) == 4 and cv2.contourArea(cnt) > 1000 and cv2.isContourConvex(cnt):
                    cnt = cnt.reshape(-1, 2)
                    max_cos = np.max([angle(cnt[i], cnt[(i+2) % 4], cnt[(i+1) % 4]) for i in range(4)])
                    if max_cos < 0.4:
                        squares.append(cnt)
    return squares

def draw_squares(img, squares):
    for sq in squares:
        cv2.polylines(img, [sq], True, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.imshow('Square Detection Demo', img)

if __name__ == '__main__':
    images = ["2stickies.jpg", "manyStickies.jpg","easy.png"]
    # images = ["manyStickies.jpg"]
    # images = ["2stickies.jpg"]
    thresh = 50
    N = 5

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not load {img_path}")
            continue

        squares = find_squares(img)
        draw_squares(img, squares)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
