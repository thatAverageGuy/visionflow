"""Source and artifact fingerprints."""
from hashlib import file_digest
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()
