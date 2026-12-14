import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def raw_rows():
    """Six raw LIAR-PLUS-style rows (16 columns) incl. one invalid label."""
    base = ["0", "1.json", "false", "Says taxes went up 50 percent.", "taxes", "jane-doe", "Senator",
            "Ohio", "republican", "1", "3", "2", "0", "1", "a tv ad", "Ruling text."]
    rows = []
    for i, lab in enumerate(["false", "true", "half-true", "pants-fire", "mostly-true", "nonsense"]):
        r = base.copy()
        r[1], r[2], r[3] = f"{i}.json", lab, f"Claim number {i} about taxes."
        rows.append(r)
    return pd.DataFrame(rows)
