"""Regression test for the end-to-end demo script.

`examples/end_to_end_demo.py` used two names (`transport` and `runtime`) that
only existed as locals of the individual demo functions, so `run_all_demos()`
raised NameError.  flake8 reported it as F821, but the script itself was never
executed by CI.  Running it here keeps the example working.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "examples"))

import end_to_end_demo  # noqa: E402


def test_run_all_demos_completes(capsys):
    end_to_end_demo.run_all_demos()
    out = capsys.readouterr().out
    assert "ALL DEMOS PASSED" in out


def test_demo_registers_the_demo_agents():
    from src.discovery.resolver import FLEET_REGISTRY

    assert "AgentA" in FLEET_REGISTRY
    assert "AgentB" in FLEET_REGISTRY


def test_demo_trust_tracking_returns_its_runtime():
    runtime, transport = end_to_end_demo.demo_trust_tracking()
    assert runtime is not None
    assert transport is not None
    assert runtime.trust.get_score("AgentB") == 0.7
