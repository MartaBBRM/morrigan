"""Words for messages."""


def amount(count: int, unit: str) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 weight, 2 weights."""
    return f"1 {unit}" if count == 1 else f"{count} {unit}s"
