"""Fetch the public earnings demo extracts and pinned constituent list."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


CALENDAR = "https://firstratedata.com/api-f/v1/earnings_release/calendar"
OPTIONS = "?sort=asc&type=csv&userid=test"
SOURCES = {
    "constituents.csv": (
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
        "acefec7a862a61373ec91c7ca335b01926f70ff2/data/constituents.csv"
    ),
    "firstrate-2025.csv": f"{CALENDAR}/2024-11-30/2025-11-29{OPTIONS}",
    "firstrate-2026.csv": f"{CALENDAR}/2025-11-30/2026-11-29{OPTIONS}",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for filename, url in SOURCES.items():
        target = args.directory / filename
        if not target.exists():
            with urlopen(url, timeout=60) as response:
                payload = response.read()
            if b"," not in payload.partition(b"\n")[0]:
                raise ValueError(f"Expected a CSV for {filename}")
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            try:
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"{filename}  {sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
