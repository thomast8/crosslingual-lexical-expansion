from loguru import logger


def loguru_custom_logs():
    # Define custom log levels
    logger.level("TECH_DEBUG", no=5, color="<bold><cyan>")
    logger.level("SILENT", no=60, color="<white>")
    logger.level("DOCS", no=35, color="<bold><black>")


loguru_custom_logs()
# Remove default logger
logger.remove()
