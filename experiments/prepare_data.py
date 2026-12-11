"""Run from the root with python -m experiments.prepare_data [local-archive.zip]."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from src.data import DATA, DIGEST, load

URL = "https://archive.ics.uci.edu/static/public/264/eeg+eye+state.zip"


def prepare(archive=None):
    if not DATA.exists():
        if archive:
            packed = Path(archive).read_bytes()
        else:
            with urlopen(URL, timeout=120) as response:
                packed = response.read()
        with ZipFile(BytesIO(packed)) as bundle:
            content = bundle.read(DATA.name)
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError("UCI archive member has changed.")
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(content)
    features, labels = load()
    assert features.shape == (14980, 14) and set(labels) == {0, 1}
    print(f"Verified {len(labels):,} chronological rows and {features.shape[1]} channels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?")
    prepare(parser.parse_args().archive)
