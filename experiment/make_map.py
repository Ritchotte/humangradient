"""Give every feature a fixed place in 3D for the brain page.

python -m experiment.make_map --brain fake
"""

import argparse
import json
import math
import random
from pathlib import Path

from experiment import files


def pretend_map() -> list[dict]:
    """Made-up clusters, so the page can be built and tested without the real model."""
    from brain.fake import FEATURES_PER_LAYER, LAYERS

    rng = random.Random(4)
    centres = []
    for i in range(14):  # points spread evenly over a sphere
        height = 1 - 2 * (i + 0.5) / 14
        turn = i * math.pi * (3 - math.sqrt(5))
        flat = math.sqrt(1 - height**2)
        centres.append([0.75 * flat * math.cos(turn), 0.75 * height, 0.75 * flat * math.sin(turn)])
    return [
        {
            "layer": layer,
            "id": i,
            **{
                axis: round(value + rng.gauss(0, 0.17), 3)
                for axis, value in zip("xyz", centres[(i + layer) % 14], strict=True)
            },
            "label": f"Pretend feature {i}",
        }
        for layer in LAYERS
        for i in range(FEATURES_PER_LAYER)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", choices=["fake", "gemma"], default="fake")
    args = parser.parse_args()
    if args.brain == "gemma":
        from brain.scope import real_map

        pool = set(json.loads(files.pool_file("gemma").read_text("utf-8"))["pool"])
        features = real_map([q.text for q in files.load_questions() if q.id in pool])
        # On a rented machine only data/ and results/ are kept. Copy it to api/data after.
        path = files.DATA / "brain-map-gemma.json"
    else:
        features = pretend_map()
        path = Path("api/data/brain-map-fake.json")
    path.write_text(json.dumps(features, separators=(",", ":")), encoding="utf-8")
    print(f"Placed {len(features)} features in {path}")


if __name__ == "__main__":
    main()
