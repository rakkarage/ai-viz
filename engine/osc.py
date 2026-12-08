"""Minimal OSC encoder (no dependencies) so the engine can drive
TouchDesigner / Resolume / Max / Blender with real OSC packets.
"""
import struct


def _pad(n):
    return (4 - (n % 4)) % 4


def _str(s):
    b = s.encode("utf-8") + b"\x00"
    return b + b"\x00" * _pad(len(b))


def message(address, *args):
    """Build one OSC message. Args may be float, int, str, or bool."""
    tags = ","
    payload = b""
    for a in args:
        if isinstance(a, bool):
            tags += "T" if a else "F"
            payload += b"\x01" if a else b"\x00"
        elif isinstance(a, int):
            tags += "i"
            payload += struct.pack(">i", a)
        elif isinstance(a, float):
            tags += "f"
            payload += struct.pack(">f", a)
        elif isinstance(a, str):
            tags += "s"
            payload += _str(a)
        else:
            raise TypeError(type(a))
    return _str(address) + _str(tags) + payload


def bundle(messages):
    """OSC bundle with an immediate timetag. Elements are padded to 4 bytes."""
    data = b"".join(m + b"\x00" * ((4 - (len(m) % 4)) % 4) for m in messages)
    return b"#bundle\x00" + struct.pack(">q", 0) + struct.pack(">i", len(data)) + data
