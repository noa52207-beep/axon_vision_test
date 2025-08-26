# main.py
from multiprocessing import get_context
from shared_buffer import FrameShape, SharedFrameBuffer
from streamer import streamer_proc, SENTINEL
from detector import detector_proc
from presenter import presenter_proc
import cv2

if __name__ == "__main__":
    slots = 20

    cap = cv2.VideoCapture(r"C:\Users\sarah.foox\Downloads\__תיקיה חדשה\axon_vision_test\recording\People-6387.mp4")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0
    cap.release()

    shape = FrameShape(slots=slots, height=height, width=width, channels=3)
    buf = SharedFrameBuffer(name="", shape=shape, create=True)

    ctx = get_context("spawn")
    free_slots_queue = ctx.Queue(maxsize=20)

    # Initialize free slots
    for i in range(shape.slots):
        free_slots_queue.put(i)

    frames_queue = ctx.Queue(maxsize=20)
    results_queue = ctx.Queue(maxsize=20)

    video_path = "People-6387.mp4"

    proc_stream = ctx.Process(
        target=streamer_proc,
        args=(video_path, frames_queue, buf.name, shape, free_slots_queue)
    )
    proc_detect = ctx.Process(
        target=detector_proc,
        args=(frames_queue, results_queue, buf.name, shape)
    )
    proc_present = ctx.Process(
        target=presenter_proc,
        args=(results_queue, free_slots_queue, buf.name, shape, fps)
    )

    try:
        proc_stream.start()
        proc_detect.start()
        proc_present.start()

        # wait all processes
        proc_stream.join()
        proc_detect.join()
        proc_present.join()
    finally:
        # clean memory
        buf.close()
        buf.unlink()

