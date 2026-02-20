import logging
import sys
from logging.handlers import RotatingFileHandler

from pythonjsonlogger import jsonlogger

from llm_trace_normalizer.core.config import normalization_config


def setup_logging(log_level: str = None, log_file: str = None) -> logging.Logger:
    """Setup structured logging for the application.
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file to write logs to
        
    Returns:
        Configured logger instance
    """

    if log_level is None:
        log_level = normalization_config.log_level
    if log_file is None:
        log_file = normalization_config.log_file
    
    logger = logging.getLogger("llm_trace_normalizer")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    logger.handlers = []
    
    json_formatter = jsonlogger.JsonFormatter(
        "%(timestamp)s %(level)s %(name)s %(message)s"
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(json_formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10_485_760,  # 10MB
            backupCount=5
        )
        file_handler.setFormatter(json_formatter)
        logger.addHandler(file_handler)
    
    return logger


logger = setup_logging()


def get_logger(name: str) -> logging.Logger:
    """Get a child logger with the given name."""
    return logging.getLogger(f"llm_trace_normalizer.{name}")
