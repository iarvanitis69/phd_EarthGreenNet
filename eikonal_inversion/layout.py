"""Recognize verified pre-reorganization code hashes without changing run outputs."""
import json
from pathlib import Path


def code_signature_matches(actual: str, expected: str, record: Path) -> bool:
    """Accept only known legacy hashes bound to this exact reorganized source.

    Any subsequent implementation edit changes expected and disables the layout
    migration automatically. Input/configuration checks remain mandatory.
    """
    if actual == expected:
        return True
    if not record.exists():
        return False
    migration = json.loads(record.read_text())
    return (migration['current_code_signature'] == expected
            and actual in migration['legacy_code_signatures'])
