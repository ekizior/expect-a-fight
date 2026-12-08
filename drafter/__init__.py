import sys
from pathlib import Path

_SPIRE_PYTHON = Path(__file__).resolve().parent.parent / "spire-mentor" / "sts2-pycli" / "python"
if str(_SPIRE_PYTHON) not in sys.path:
    sys.path.insert(0, str(_SPIRE_PYTHON))
