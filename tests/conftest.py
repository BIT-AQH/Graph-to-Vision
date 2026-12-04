import pytest
from PIL import Image

from graph2vision.datasets import normalize


@pytest.fixture
def samples(tmp_path):
    rows = []
    for i in range(8):
        paths = []
        for j in range(3):
            path = f"graph{i}_{j}.png"
            Image.new("RGB", (16, 16), (i*20, j*30, 80)).save(tmp_path / path)
            paths.append(path)
        rows.append(normalize({"type": "flowchart", "cluster": f"c{i}", "question": f"Q{i}",
                               "reference": "A", "difficulty": "easy", "images": paths}))
    return rows, tmp_path
