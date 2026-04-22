import asyncio
import time
from collections import deque

class InferenceItem:
    def __init__(self, image, future, **kwargs):
        self.image = image
        self.future = future
        self.kwargs = kwargs


class BatchInferenceManager:
    def __init__(
        self,
        run_batch_fn,
        max_batch_size=8,
        max_wait_seconds=5
    ):
        self.run_batch_fn = run_batch_fn
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_seconds

        self.queue = deque()
        self.lock = asyncio.Lock()
        self.running = True

        asyncio.create_task(self._worker_loop())

    async def infer_one(self, image, **kwargs):
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        async with self.lock:
            self.queue.append(InferenceItem(image, future, **kwargs))

        return await future

    async def _worker_loop(self):
        while self.running:
            start = time.time()
            batch = []

            while time.time() - start < self.max_wait:
                async with self.lock:
                    while self.queue and len(batch) < self.max_batch_size:
                        batch.append(self.queue.popleft())

                if len(batch) >= self.max_batch_size:
                    break

                await asyncio.sleep(0.01)

            if not batch:
                continue

            images = [item.image for item in batch]
            kwargs = batch[0].kwargs

            try:
                results = self.run_batch_fn(images, **kwargs)

                for item, res in zip(batch, results):
                    item.future.set_result(res)

            except Exception as e:
                for item in batch:
                    item.future.set_exception(e)

