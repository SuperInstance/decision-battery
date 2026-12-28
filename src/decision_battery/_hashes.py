"""Hash checking for user-fetched model weights.

Adapters in this package never bundle weights and never download them.
When a user supplies expected sha256 values, ``verify_hashes`` checks
the files on disk against them before any model is loaded.
"""
import hashlib
import os


class HashMismatchError(RuntimeError):
    """A file's sha256 does not match the expected value."""


def sha256_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_hashes(expected):
    """Check ``{path: expected_sha256}``. Returns {path: actual_sha256}.
    Raises FileNotFoundError for a missing file and HashMismatchError
    for a mismatch. Comparison is case-insensitive."""
    out = {}
    for path, want in expected.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"expected model file not found: {path}")
        got = sha256_file(path)
        if got.lower() != str(want).lower():
            raise HashMismatchError(
                f"sha256 mismatch for {path}: expected {want}, got {got}")
        out[path] = got
    return out
