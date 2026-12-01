"""Retry transient Windows sharing violations when publishing progress JSON."""
import time
import bootstrap


def dump(path, value):
    for attempt in range(20):
        try:
            return bootstrap.dump(path, value)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05 * min(attempt + 1, 5))
