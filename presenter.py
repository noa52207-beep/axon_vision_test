# presenter.py
import cv2
from datetime import datetime

SENTINEL = None


def presenter_proc(results_queue, window_name="Presenter"):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        msg = results_queue.get()
        if msg is SENTINEL:
            break

        frame = msg["frame"].copy()  # save frame
        boxes = msg.get("boxes", [])

        # Drawing rectangles
        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Writing the current time
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now_str, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        # view
        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
