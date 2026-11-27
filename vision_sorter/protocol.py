"""ASCII framing compatible with CB3 socket_read_ascii_float(3)."""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
from .vision import Status

MAX_ID = 2_000_000_000
REQUEST = re.compile(rb"CAPTURE ([1-9][0-9]{0,9})\n")
MAX_LINE = 64

def parse_request(line: bytes) -> int:
    match = REQUEST.fullmatch(line)
    if not match:
        raise ValueError("Expected CAPTURE <positive-request-id> followed by LF")
    request_id = int(match[1])
    if request_id > MAX_ID:
        raise ValueError("Request identifier outside supported range")
    return request_id

@dataclass(frozen=True)
class Reply:
    request_id: int
    class_code: int
    status: int

    def encode(self):
        self.validate(self.request_id)
        return f"({self.request_id},{self.class_code},{int(self.status)})\n".encode("ascii")

    def validate(self, expected):
        if (self.request_id != expected or not 1 <= self.request_id <= MAX_ID
                or self.class_code not in (0,1,2) or self.status not in {int(s) for s in Status}):
            raise ValueError("Stale, malformed, or unsupported reply")
        if (self.status == Status.OK) != (self.class_code in (1,2)):
            raise ValueError("Inconsistent classification/status pair")
        return self

def decode_reply(line: bytes, expected: int) -> Reply:
    text = line.decode("ascii")
    if not text.endswith("\n") or not text.startswith("(") or not text.rstrip("\n").endswith(")"):
        raise ValueError("Malformed reply frame")
    pieces = text.strip()[1:-1].split(",")
    if len(pieces) != 3:
        raise ValueError("Reply must contain exactly three numbers")
    numbers = [float(p) for p in pieces]
    if any(not math.isfinite(n) or n != int(n) for n in numbers):
        raise ValueError("Reply values must be finite integers")
    return Reply(*(int(n) for n in numbers)).validate(expected)
