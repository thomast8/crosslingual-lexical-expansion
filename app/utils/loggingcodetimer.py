import time

from loguru import logger


class LoggingCodeTimer:
    def __init__(self, name):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        end_time = time.perf_counter()
        execution_time = (end_time - self.start_time) * 1000  # Convert to milliseconds
        logger.debug(f"Code block '{self.name}' took: {execution_time:.3f} ms")
