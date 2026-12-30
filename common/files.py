"""File checksums: file_md5, the plain md5 of a file."""
import hashlib


def file_md5(path: str, block_bytes: int = 1 << 24) -> str:
    """The md5 of the whole file, read in blocks."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()
