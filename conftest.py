"""Make the repository importable for the test suite.

The modules under test live outside an installed package, so the directories
that hold them are put on sys.path before pytest imports the test modules.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "examples"))
