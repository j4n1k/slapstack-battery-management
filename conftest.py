import os
import sys

# Make the repository root importable so that `experiments.*` and `tests.*`
# packages resolve when pytest is invoked from any directory. This keeps
# simulation/episode-runner imports working without per-test sys.path hacks.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
