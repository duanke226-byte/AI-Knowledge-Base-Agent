import subprocess
import sys
from pathlib import Path


def test_project_entry_point():
    entry = Path(__file__).resolve().parents[1] / "app.py"
    result = subprocess.run(
        [sys.executable, str(entry)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "AI Knowledge Base Agent | Phase 0"
