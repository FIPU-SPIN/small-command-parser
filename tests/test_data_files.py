"""The dataset files are the ones all runs used."""
import hashlib

from data import FILES, RAW


def test_checksums():
    sums = dict(reversed(line.split()) for line in (RAW / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert set(sums) == set(FILES.values())
    for name, value in sums.items():
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == value, name
