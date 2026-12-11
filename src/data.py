"""Read the original UCI file in acquisition order."""
from hashlib import sha256
from pathlib import Path

import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "EEG Eye State.arff"
RESULTS = ROOT / "results"
DIGEST = "e6eccba033d8ce56d38d2f0cca2087356705425a5a2ddbb1012ef3b892bd5a4b"


def load():
    if sha256(DATA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI file checksum. Run the preparation script.")
    records, _ = arff.loadarff(DATA)
    frame = pd.DataFrame(records)
    labels = frame.pop("eyeDetection").astype(int)
    return frame, labels
