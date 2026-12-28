"""Exercise the sample's raw-float interface and stream termination."""

from array import array
from pathlib import Path
import subprocess
import sys
import tempfile


def run(tool, impulse, block, data, *flags):
    return subprocess.run([tool, *flags, str(block), str(impulse)], input=data,
                          capture_output=True)


def main(tool):
    with tempfile.TemporaryDirectory() as temp:
        impulse = Path(temp) / "impulse.f32"
        taps = array("f", [(i % 13 - 6) / 64.0 for i in range(257)])
        impulse.write_bytes(taps.tobytes())
        for count in (28, 29):
            samples = array("f", [(i % 11 - 5) / 16.0 for i in range(count)])
            reference = [sum(x * taps[i - j] for j, x in enumerate(samples)
                             if 0 <= i - j < len(taps))
                         for i in range(len(taps) + len(samples) - 1)]
            for flags in ((), ("-u",)):
                result = run(tool, impulse, 4, samples.tobytes(), *flags)
                output = array("f")
                output.frombytes(result.stdout)
                assert result.returncode == 0, result.stderr
                assert len(output) == len(reference)
                assert all(abs(a - b) < 2e-5 for a, b in zip(output, reference))
        empty = run(tool, impulse, 4, b"")
        assert empty.returncode == 0 and not empty.stdout
        assert run(tool, impulse, 4, b"\x00").returncode != 0
        assert run(tool, impulse, 3, b"").returncode != 0
        impulse.write_bytes(b"\x00")
        assert run(tool, impulse, 4, b"").returncode != 0


if __name__ == "__main__":
    main(sys.argv[1])
