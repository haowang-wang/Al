import cv2
import numpy as np
import utils
from kalman import Kalman

# Kalman参数
A = np.array([[1, 0, 0, 0, 1, 0],
              [0, 1, 0, 0, 0, 1],
              [0, 0, 1, 0, 0, 0],
              [0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1]])
B = None
Q = np.eye(A.shape[0]) * 0.1
H = np.array([[1, 0, 0, 0, 0, 0],
              [0, 1, 0, 0, 0, 0],
              [0, 0, 1, 0, 0, 0],
              [0, 0, 0, 1, 0, 0]])
R = np.eye(H.shape[0]) * 1
P = np.eye(A.shape[0])

def detect_balls(frame):
    # 检测更宽泛的绿色小球
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([30, 80, 80])
    upper = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 100:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append([x, y, x + w, y + h])
    return boxes

def main():
    cap = cv2.VideoCapture(0)
    state_list = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        meas_list_frame = detect_balls(frame)
        # Kalman预测
        for target in state_list:
            target.predict()
        mea_list = [utils.box2meas(mea) for mea in meas_list_frame]
        state_rem_list, mea_rem_list, match_list = Kalman.association(state_list, mea_list)
        # 未匹配的状态更新或删除
        state_del = []
        for idx in state_rem_list:
            status, _, _ = state_list[idx].update()
            if not status:
                state_del.append(idx)
        state_list = [state_list[i] for i in range(len(state_list)) if i not in state_del]
        # 新目标
        for idx in mea_rem_list:
            state_list.append(Kalman(A, B, H, Q, R, utils.mea2state(mea_list[idx]), P))
        # 可视化
        for mea in meas_list_frame:
            cv2.rectangle(frame, tuple(mea[:2]), tuple(mea[2:]), (0,255,0), 2)
        for kalman in state_list:
            pos = utils.state2box(kalman.X_posterior)
            cv2.rectangle(frame, tuple(pos[:2]), tuple(pos[2:]), kalman.track_color, 2)
            # 轨迹
            tracks_list = kalman.track
            for idx in range(len(tracks_list) - 1):
                last_frame = tracks_list[idx]
                cur_frame = tracks_list[idx + 1]
                cv2.line(frame, last_frame, cur_frame, kalman.track_color, 2)
        cv2.imshow('Demo', frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC退出
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()