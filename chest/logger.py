import os
import logging
from datetime import datetime

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')

_logger_instance = None

def get_logger():
    global _logger_instance
    if _logger_instance is not None:
        return _logger_instance

    if not os.path.exists(LOGS_DIR):
        os.makedirs(LOGS_DIR, exist_ok=True)

    # Keep only the latest 9 logs before creating the 10th
    log_files = []
    for f in os.listdir(LOGS_DIR):
        if f.endswith('.log'):
            path = os.path.join(LOGS_DIR, f)
            log_files.append((path, os.path.getmtime(path)))

    log_files.sort(key=lambda x: x[1])

    while len(log_files) >= 10:
        oldest_path, _ = log_files.pop(0)
        try:
            os.remove(oldest_path)
        except OSError:
            pass

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOGS_DIR, f"session_{timestamp}.log")

    logger = logging.getLogger("chest_ocr")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)

        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

    _logger_instance = logger
    return logger

logger = get_logger()
