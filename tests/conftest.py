from pathlib import Path

import pytest

AMIRA_REFERENCE = Path(__file__).resolve().parents[1] / "data" / "amira_reference"


@pytest.fixture
def amira_reference():
    """Directory of git-ignored Amira reference datasets; skips if absent."""
    if not AMIRA_REFERENCE.is_dir():
        pytest.skip(f"Amira reference data not found at {AMIRA_REFERENCE}")
    return AMIRA_REFERENCE
