"""Regression tests for task expiry (src/cooperative_types.py).

`expires_at` is written as a UTC wall-clock string, so it has to be read back
as UTC.  These tests run in several timezones so a local-time interpretation
cannot pass by accident on a UTC runner.
"""

import calendar
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cooperative_types import CooperativeTask  # noqa: E402


@pytest.fixture(params=["UTC", "Etc/GMT+9", "Etc/GMT-9"])
def timezone(request):
    """Run the test in a specific timezone (UTC, UTC-9, UTC+9)."""
    original = os.environ.get("TZ")
    os.environ["TZ"] = request.param
    time.tzset()
    try:
        yield request.param
    finally:
        if original is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original
        time.tzset()


def test_task_with_zero_timeout_is_expired(timezone):
    task = CooperativeTask.create("Quill", "Oracle1", "ping", {}, timeout_ms=0)
    time.sleep(0.001)
    assert task.is_expired()


def test_task_with_a_long_timeout_is_not_expired(timezone):
    task = CooperativeTask.create("Quill", "Oracle1", "ping", {}, timeout_ms=3600000)
    assert not task.is_expired()


def test_task_past_its_expiry_is_expired(timezone):
    """An expiry an hour in the past must be recognised in every timezone."""
    task = CooperativeTask.create("Quill", "Oracle1", "ping", {}, timeout_ms=60000)
    task.expires_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    assert task.is_expired()


def test_expires_at_is_a_utc_timestamp(timezone):
    task = CooperativeTask.create("Quill", "Oracle1", "ping", {}, timeout_ms=60000)
    epoch = calendar.timegm(time.strptime(task.expires_at, "%Y-%m-%dT%H:%M:%SZ"))
    assert abs(epoch - time.time()) <= 61


def test_created_at_is_a_utc_timestamp(timezone):
    task = CooperativeTask.create("Quill", "Oracle1", "ping", {})
    epoch = calendar.timegm(time.strptime(task.created_at, "%Y-%m-%dT%H:%M:%SZ"))
    assert abs(epoch - time.time()) <= 61
