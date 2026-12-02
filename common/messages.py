"""Progress messages in the "[TAG] text" style used by every script of the paper reproduction."""


def log(tag: str, text: str) -> None:
    """Print "[TAG] text" and flush, so messages appear in SLURM logs as they happen."""
    print(f"[{tag}] {text}", flush=True)
