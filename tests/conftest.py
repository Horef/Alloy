"""Pytest hooks shared by every test: `live` tests run only when `-m live` selects them."""
import pytest


def pytest_collection_modifyitems(config, items):
    # `-m ''` ("everything") must not reach a paid endpoint, so the marker expression has to name `live`.
    if "live" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="live test: run with `pytest -m live` (makes paid model calls)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
