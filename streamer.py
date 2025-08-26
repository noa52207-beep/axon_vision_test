# streamer.py
from multiprocessing import Process, Queue
import cv2
import time
import sys

SENTINEL = None


def streamer_proc(rec_path, queue):
    cap = cv2.VideoCapture(r"C:\Users\sarah.foox\Downloads\__תיקיה חדשה\axon_vision_test\recording\People-6387.mp4")

    if not cap.isOpened():
        print(f"Error: cannot open {rec_path}", file=sys.stderr)
        queue.put(SENTINEL)
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            queue.put(SENTINEL)  # end recording
            break
        ts = time.time()
        queue.put({"frame": frame, "ts": ts})
    cap.release()


if __name__ == "__main__":
    frames_queue = Queue(maxsize=20)
    img_proc = Process(target=streamer_proc, args=("People-6387.mp4", frames_queue))

    img_proc.start()

    while True:
        msg = frames_queue.get()
        if msg is SENTINEL:
            print("Done")
            break
        print("Got frame at", msg["ts"], "size:", msg["frame"].shape)

    img_proc.join()

