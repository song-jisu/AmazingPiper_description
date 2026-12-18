from pathlib import Path

import numpy as np

from sam_mask import Segmenter

out = Path(__file__).parent / "results/depth_audit"
s = Segmenter()
for name in ["1280", "848", "earlier"]:
    f = np.load(out / f"{name}.npz")
    masks = {}
    for key, xy in [
        ("orange", (806, 588)),
        ("purple", (885, 530)),
        ("blue", (933, 535)),
    ]:
        try:
            m, score = s.predict(f["rgb"], xy)
            print(name, key, score, flush=True)
            masks[key] = m
        except ValueError:
            pass
    np.savez_compressed(out / f"{name}_masks.npz", **masks)
