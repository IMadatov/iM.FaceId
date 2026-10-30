import logging

import pytest

from app.main import _configure_logging


@pytest.fixture
def root_logger():
    """Restore global logging state after the test.

    basicConfig mutates the root logger process-wide, so a test that calls
    it must put the root logger back or it leaks into every later test.

    Tests using this fixture call reset() as their first statement rather
    than relying on fixture setup: pytest's logging plugin adds its capture
    handler when the call phase begins, i.e. AFTER fixtures run. Clearing
    only in setup leaves root non-empty by the time the body executes, and
    _configure_logging no-ops on a non-empty root by design.
    """
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level

    def reset() -> logging.Logger:
        root.handlers = []
        root.setLevel(logging.WARNING)
        return root

    try:
        yield reset
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)


def test_app_loggers_discard_info_without_configuration(root_logger):
    """The defect this module exists to prevent.

    An unconfigured root logger sits at WARNING with no handlers, so every
    logger.info() in the app is dropped -- including the per-request
    challenge line that docs/LIVENESS_API.md's tuning workflow collects.
    Confirmed in the running container before _configure_logging existed:
    root level WARNING, root handlers [].

    Note this test does NOT use caplog. pytest's caplog fixture attaches its
    own handler and caplog.at_level() forces the level, which is exactly why
    the rest of the suite could assert on the challenge log line while that
    line never appeared in production.
    """
    root_logger()
    assert not logging.getLogger("app.api.challenge_routes").isEnabledFor(logging.INFO)


def test_configure_logging_lets_info_records_through(root_logger):
    root = root_logger()
    _configure_logging("INFO")
    assert logging.getLogger("app.api.challenge_routes").isEnabledFor(logging.INFO)
    assert root.handlers, "root must end up with a handler"


def test_configure_logging_accepts_a_lowercase_level(root_logger):
    root_logger()
    _configure_logging("debug")
    assert logging.getLogger("app.main").isEnabledFor(logging.DEBUG)


def test_configure_logging_does_not_clobber_an_existing_configuration(root_logger):
    """basicConfig is called without force=True, on purpose.

    An operator running uvicorn --log-config has already given root its
    handlers; replacing them would silently discard their setup.
    """
    root = root_logger()
    existing = logging.StreamHandler()
    root.addHandler(existing)
    root.setLevel(logging.ERROR)

    _configure_logging("INFO")

    assert root.handlers == [existing]
    assert root.level == logging.ERROR


def test_the_challenge_log_line_reaches_a_handler_after_configuration(root_logger):
    """End-to-end: configure, drive a real request, read the sink.

    This is the assertion that would have failed before the fix.
    """
    records: list[logging.LogRecord] = []

    class Sink(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    root = root_logger()
    _configure_logging("INFO")
    root.addHandler(Sink())

    from tests.test_api_challenge import URL, _body, _client, _textured_b64

    with _client() as client:
        assert client.post(URL, json=_body(far=_textured_b64(200))).status_code == 200

    messages = [r.getMessage() for r in records]
    assert any(m.startswith("challenge outcome=ok") for m in messages), messages
