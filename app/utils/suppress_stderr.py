import contextlib
import os
import sys


@contextlib.contextmanager
def suppress_stderr_fd():
    """A context manager that redirects the stderr file to os.devnull.

    This suppresses all output to stderr within the context.
    """
    with open(os.devnull, "w") as devnull:
        # Flush the Python-level stderr
        sys.stderr.flush()
        # Save the original stderr file descriptor
        original_stderr_fd = sys.stderr.fileno()
        saved_fd = os.dup(original_stderr_fd)
        try:
            # Redirect stderr to devnull
            os.dup2(devnull.fileno(), original_stderr_fd)
            yield
        finally:
            # Restore the original stderr file descriptor
            os.dup2(saved_fd, original_stderr_fd)
            os.close(saved_fd)
