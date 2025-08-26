# main.py
from multiprocessing import get_context
from streamer import streamer_proc, SENTINEL
from detector import detector_proc
from presenter import presenter_proc

if __name__ == "__main__":
    ctx = get_context("spawn")

    frames_queue = ctx.Queue(maxsize=20)
    results_queue = ctx.Queue(maxsize=20)

    video_path = "People-6387.mp4"

    proc_stream = ctx.Process(target=streamer_proc, args=(video_path, frames_queue))
    proc_detect = ctx.Process(target=detector_proc, args=(frames_queue, results_queue))
    proc_present = ctx.Process(target=presenter_proc, args=(results_queue,))

    proc_stream.start()
    proc_detect.start()
    proc_present.start()

    proc_stream.join()
    proc_detect.join()
    proc_present.join()
