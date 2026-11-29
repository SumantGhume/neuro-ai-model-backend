import sys
import logging
import json
from datetime import datetime
from app.core.config import settings

class JSONFormatter(logging.Formatter):
    """
    Format logs as structured JSON for log collectors (ELK, Loki, Datadog)
    """
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)

def setup_logger() -> logging.Logger:
    logger = logging.getLogger("neuroai_microservices")
    logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    if settings.ENVIRONMENT == "production":
        handler.setFormatter(JSONFormatter())
    else:
        standard_format = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] (%(name)s) %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(standard_format)

    logger.handlers = [handler]
    logger.propagate = False
    return logger

logger = setup_logger()
