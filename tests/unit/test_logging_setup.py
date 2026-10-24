def test_logger_factory_returns_stdlib_logger():
    import logging

    from lib.logging_setup import get_logger

    logger = get_logger("rsw.test")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "rsw.test"
