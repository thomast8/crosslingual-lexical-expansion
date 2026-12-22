import sys

from loguru import logger


# Custom sink to overwrite lines in the console
class OverwriteConsole:
    def __init__(self):
        self.last_message_length = 0

    def write(self, message):
        # Clear the previous line
        sys.stdout.write("\r" + " " * self.last_message_length)
        sys.stdout.flush()

        # Write the new message
        sys.stdout.write("\r" + message.strip())
        sys.stdout.flush()

        # Update the last message length
        self.last_message_length = len(message.strip())

    def flush(self):
        # Ensure output is flushed
        sys.stdout.flush()


def loguru_set_level(log_level):
    logger.remove()

    if log_level == "INFO":
        logger.add(
            sys.stderr,
            level="INFO",
            format="<green>{time:HH:mm:ss}</green> | " "<level>{level: <8}</level> | " "<level>{message}</level>",
            colorize=True,
        )
    elif log_level == "DEBUG":
        logger.add(
            sys.stderr,
            level="DEBUG",  # Logs DEBUG, INFO, WARNING, ERROR, CRITICAL
            format="<green>{time:HH:mm:ss}</green> | " "<level>{level: <8}</level> | " "<level>{message}</level>",
            colorize=True,
        )
    elif log_level == "TECH_DEBUG":
        logger.add(
            sys.stderr,
            level="TECH_DEBUG",  # Set to TECH_DEBUG to include TECH_DEBUG and higher
            format="<green>{time:HH:mm:ss}</green> | " "<level>{level: <8}</level> | " "<level>{message}</level>",
            colorize=True,
        )
    elif log_level == "SILENT":
        # No sinks are added, effectively disabling logging
        pass
    elif log_level == "DOCS":
        logger.add(
            OverwriteConsole(),
            level="DOCS",
            format="<level>{message}</level>",
            colorize=True,
        )

    # Add a sink for logging to a file with a fixed level, except when SILENT
    if log_level != "SILENT":
        logger.add("crosslingual_lexical_expansion.log", rotation="10 MB", level="INFO")

    return logger
