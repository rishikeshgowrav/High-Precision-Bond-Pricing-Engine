#!/bin/sh
# Tests, end-to-end valuation of the sample data, determinism check, benchmark.
set -eu
echo "=== Test suite ==="
python -m pytest
echo
python -m bondengine demo --out out
