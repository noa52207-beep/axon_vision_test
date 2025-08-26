# detector.py
from shared_buffer import SharedFrameBuffer
import cv2
import time
import imutils

SENTINEL = None


def detector_proc(frames_queue, results_queue, shm_name, shape, min_area_pixels=500):
    shared_buffer = SharedFrameBuffer(shm_name, shape, create=False)
    prev_gray = None
    counter = 0

    while True:
        msg = frames_queue.get()
        if msg is SENTINEL:
            results_queue.put(SENTINEL)
            break

        slot = msg["slot"]
        frame = shared_buffer.slot_view(slot)
        ts = msg.get("ts", time.time())

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        boxes = []
        if counter == 0:
            prev_gray = gray_frame
            counter += 1
        else:
            diff = cv2.absdiff(gray_frame, prev_gray)
            thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)

            cnts = cv2.findContours(thresh.copy(),
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
            cnts = imutils.grab_contours(cnts)

            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if w * h >= min_area_pixels:
                    boxes.append((x, y, w, h))

            prev_gray = gray_frame
            counter += 1

        results_queue.put({"slot": slot, "ts": ts, "boxes": boxes})
