"""Synthesise the reply chime (static/audio/reply-chime.wav).

The chime is generated here from sine partials, so it is our own work and
needs no third-party licence. Standard library only.

    python tools/make_reply_chime.py                  # writes the shipped preset
    python tools/make_reply_chime.py --all OUT_DIR    # every preset, to audition
    python tools/make_reply_chime.py --preset bell    # ship another preset
"""

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path

RATE = 44100
PEAK = 0.25  # about -12 dBFS
ATTACK = 0.005
OUT = Path(__file__).resolve().parent.parent / "static" / "audio" / "reply-chime.wav"

E5, G5, B5, A5 = 659.25, 783.99, 987.77, 880.0

# (frequency Hz, start s, decay time constant s) per note; partials are
# (multiple of the fundamental, relative level) and decay faster the higher
# they are, which is what makes it read as a struck bar rather than a beep.
PRESETS = {
    "rising-fifth": {"notes": [(E5, 0.0, 0.16), (B5, 0.11, 0.20)], "length": 0.8},
    "bell": {"notes": [(A5, 0.0, 0.28)], "length": 0.9},
    "falling-third": {"notes": [(B5, 0.0, 0.16), (G5, 0.12, 0.22)], "length": 0.85},
}
PARTIALS = ((1.0, 1.0), (2.0, 0.22), (4.0, 0.08))
DEFAULT_PRESET = "rising-fifth"


def render(preset: str) -> list[float]:
    spec = PRESETS[preset]
    total = int(spec["length"] * RATE)
    samples = [0.0] * total
    for freq, start, decay in spec["notes"]:
        first = int(start * RATE)
        for i in range(first, total):
            t = (i - first) / RATE
            attack = min(1.0, t / ATTACK)
            value = 0.0
            for multiple, level in PARTIALS:
                value += level * math.exp(-t * multiple / decay) * math.sin(2 * math.pi * freq * multiple * t)
            samples[i] += attack * value
    # Fade the last 30 ms so the file never ends on a click.
    fade = int(0.03 * RATE)
    for i in range(fade):
        samples[total - 1 - i] *= i / fade
    loudest = max(abs(s) for s in samples) or 1.0
    return [s / loudest * PEAK for s in samples]


def write(preset: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(struct.pack("<h", int(s * 32767)) for s in render(preset))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(frames)
    print(f"{preset}: {path} ({path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--all", metavar="OUT_DIR", help="write every preset to this directory instead")
    args = parser.parse_args()
    if args.all:
        for name in PRESETS:
            write(name, Path(args.all) / f"reply-chime-{name}.wav")
    else:
        write(args.preset, OUT)


if __name__ == "__main__":
    main()
