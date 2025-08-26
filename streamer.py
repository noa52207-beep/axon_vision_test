# streamer.py
from multiprocessing import Process, Queue
from shared_buffer import FrameShape, SharedFrameBuffer
import cv2
import time
import sys

SENTINEL = None


def streamer_proc(rec_path, queue, shm_name, shape, free_slots_queue):
    shared_buffer = SharedFrameBuffer(shm_name, shape, create=False)
    cap = cv2.VideoCapture(rec_path)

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

        # writer into shared memory slot
        slot = free_slots_queue.get()  # get free slot
        shared_buffer.slot_view(slot)[:] = frame  # write to shared memory

        queue.put({"slot": slot, "ts": ts})  # sent the slot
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

