"""File checksums.

file_md5 is the plain md5 of a file. source_fingerprint is the form the ledger stores for the file a number comes
from: the plain md5, except for files over 1 GB (the md5 of the first 64 MB plus the file size, so that checking a
ledger does not read whole MuData files) and for per-pair file sets written as one path with "<pair>" (the md5 of the
files concatenated in sorted order).
"""
import glob
import hashlib
import os

LARGE_FILE_BYTES = 1 << 30          # files above this size get the short fingerprint
LARGE_FILE_HEAD_BYTES = 64 << 20    # bytes read for the short fingerprint


def file_md5(path: str, block_bytes: int = 1 << 24) -> str:
    """The md5 of the whole file, read in blocks."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(path: str, stored: str | None = None) -> str | None:
    """The fingerprint of a ledger source file, or None if the file (or every file of a "<pair>" set) is missing.

    With `stored` (the value already in the ledger) the same form is used, so a stored short fingerprint is compared
    with a short fingerprint. Without it the form is chosen by file size.
    """
    if "<pair>" in path:
        files = sorted(glob.glob(path.replace("<pair>", "*")))
        if not files:
            return None
        digest = hashlib.md5()
        for file in files:
            with open(file, "rb") as handle:
                digest.update(handle.read())
        return "concat:" + digest.hexdigest()

    if not os.path.exists(path):
        return None

    size = os.path.getsize(path)
    use_short_form = stored.startswith("size:") if stored is not None else size > LARGE_FILE_BYTES
    if use_short_form:
        with open(path, "rb") as handle:
            head = hashlib.md5(handle.read(LARGE_FILE_HEAD_BYTES)).hexdigest()
        return f"size:{size}:md5first64MB:{head}"
    return file_md5(path)
