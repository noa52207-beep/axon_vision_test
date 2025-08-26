# presenter.py
from datetime import datetime
from shared_buffer import SharedFrameBuffer
import cv2
import time

SENTINEL = None


def presenter_proc(results_queue, free_slots_queue, shm_name, shape, fps, window_name="Presenter"):
    shared_buffer = SharedFrameBuffer(shm_name, shape, create=False)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_interval = 1.0 / fps
    last_ts = time.time()

    while True:
        msg = results_queue.get()
        if msg is SENTINEL:
            break

        slot = msg["slot"]
        frame = shared_buffer.slot_view(slot)
        boxes = msg.get("boxes", [])

        # Drawing rectangles
        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Writing the current time
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now_str, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # view
        cv2.imshow(window_name, frame)

        free_slots_queue.put(slot)

        # Keep fps sync
        elapsed = time.time() - last_ts
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
        last_ts = time.time()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
