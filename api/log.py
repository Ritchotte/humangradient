"""One JSON object per log line, with the request, round and job it belongs to."""

import json
import logging
import sys
from contextvars import ContextVar

context: ContextVar[dict | None] = ContextVar("context", default=None)


class JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": self.formatTime(record),
            "level": record.levelname.lower(),
            "event": record.getMessage(),
            **(context.get() or {}),
            **getattr(record, "data", {}),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


log = logging.getLogger("human-gradient")


def set_up() -> None:
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLines())
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def event(name: str, **data) -> None:
    log.info(name, extra={"data": data})
