import logging
from src.common.logging import get_logger


def test_get_logger_returns_configured_logger():
    log = get_logger("test_mod")
    assert log.name == "test_mod"
    assert log.level in (logging.INFO, logging.DEBUG, logging.NOTSET)


def test_get_logger_is_idempotent():
    a = get_logger("repeat")
    b = get_logger("repeat")
    assert a is b
    assert len(a.handlers) == len(b.handlers)
