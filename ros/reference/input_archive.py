"""Write a copy of each exact VLM input outside the inference loop."""
from pathlib import Path
from queue import Queue
from threading import Thread

class InputArchive:
    def __init__(self, run):
        self.folder=run/"vlm_exact_inputs"
        self.folder.mkdir(exist_ok=True)
        self.queue=Queue()
        self.error=None
        self.worker=Thread(target=self.write,daemon=True)
        self.worker.start()

    def save(self,index,blob):
        if not blob:
            return ""
        path=self.folder/f"{index:06}.png"
        self.queue.put_nowait((path,blob))
        return str(path.relative_to(self.folder.parent))

    def write(self):
        while True:
            item=self.queue.get()
            if item is None:
                return
            path,blob=item
            try:
                path.write_bytes(blob)
            except OSError as error:
                self.error=repr(error)

    def finish(self):
        self.queue.put(None)
        self.worker.join(12)
        if self.error or self.worker.is_alive():
            (self.folder.parent/"input_archive_failure.txt").write_text(self.error or "archive did not flush")
