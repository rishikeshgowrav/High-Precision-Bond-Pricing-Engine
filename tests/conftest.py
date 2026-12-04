import sys
from pathlib import Path

from hypothesis import HealthCheck, settings

sys.path.insert(0, str(Path(__file__).parent))

# Derandomized: the same examples run on every machine and every run.
settings.register_profile("ci", derandomize=True, deadline=None, max_examples=120, database=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")
