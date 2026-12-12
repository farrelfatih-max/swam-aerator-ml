"""Subsistem Machine Learning IoT Swam Aerator 2.0."""
import logging

from config.settings import get_settings


def setup_logging() -> None:
    level = getattr(logging, get_settings().log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
