# shared_buffer.py
from dataclasses import dataclass
import numpy as np
from multiprocessing.shared_memory import SharedMemory

#FrameShape defines the size and layout of video frames in a shared memory buffe,
@dataclass
class FrameShape:
    slots: int # Number of slots in the shared memory buffer
    height: int
    width: int
    channels: int = 3 # Number of color channels

    @property
    def frame_bytes(self) -> int:
        # Number of bytes needed to store a single frame
        # height * width * channels (1 byte per pixel per channel)
        return self.height * self.width * self.channels

    @property
    def total_bytes(self) -> int:
        # Total bytes needed for all slots in the buffer
        # Used to allocate the shared memory block
        return self.slots * self.frame_bytes


# SharedFrameBuffer manages a block of shared memory for multiple frames
class SharedFrameBuffer:
    def __init__(self, name: str, shape: FrameShape, create: bool = False):
        self.shape = shape
        if create:
            # Create a new shared memory block with the required total size
            self.shm = SharedMemory(create=True, size=shape.total_bytes)
            self.name = self.shm.name
        else:
            self.shm = SharedMemory(name=name)
            self.name = name

        self._buf = np.ndarray((shape.total_bytes,), dtype=np.uint8, buffer=self.shm.buf)

    def slot_view(self, slot: int) -> np.ndarray:
        start = slot * self.shape.frame_bytes
        end = start + self.shape.frame_bytes
        return self._buf[start:end].reshape((self.shape.height, self.shape.width, self.shape.channels))

    def close(self):
        self.shm.close()

    def unlink(self):
        self.shm.unlink()
