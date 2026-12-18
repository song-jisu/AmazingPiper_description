from camera_hd import frames
import numpy as np
import sys, io

g = frames()
try:
    a = [next(g) for _ in range(15)]
finally:
    g.close()
f = a[-1]
q = np.stack([r["q"] for r in a])
assert np.ptp(q, axis=0).max() < 0.003
b = io.BytesIO()
np.savez_compressed(
    b,
    rgb=f["rgb"],
    K=f["K"],
    serial=f["serial"],
    q=q[-1],
    z=np.median([r["z"] for r in a], axis=0),
)
sys.stdout.buffer.write(b.getvalue())
