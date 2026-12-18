import cv2, json, numpy as np
from completion import cube_fit, masked_points, infer
from sam_mask import Segmenter
from fusion import aligned_depth
from pathlib import Path

out = Path(__file__).parent
f = np.load(out / "scene.npz")
cal = json.loads((out / "calibration.json").read_text())
assert cal["candidate_passed"] and np.allclose(f["q"], cal["q_rad"])
T = np.array(cal["T_base_cam"])
s = Segmenter()
im = f["rgb"].copy()
z, b = aligned_depth(f)
r = {}
for name, x, y in [
    ("orange", 804, 420),
    ("red", 888, 459),
    ("blue", 887, 371),
    ("purple", 845, 355),
    ("purple2", 973, 426),
]:
    mask, meta = s.predict(f["rgb"], [(x, y - 8), (x, y + 9)])
    fit = cube_fit(z, f["K"], T, mask, depth_weight="adaptive", burst=b)
    r[name] = fit
    if name == "orange":
        P = masked_points(z, f["K"], T, mask)
        np.savez_compressed(out / "target.npz", P=P, T=T, mask=mask)
        try:
            infer(P, T[:3, 3], fit)
            fit["planning"] = "accepted"
        except ValueError as e:
            fit["planning"] = str(e)
    print(
        name,
        fit["center_m"],
        fit["side_mm"],
        fit["silhouette_iou"],
        fit["depth_inliers_5mm"],
        fit.get("planning"),
        flush=True,
    )
    cv2.drawContours(
        im,
        cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0],
        -1,
        (0, 255, 0) if name == "orange" else (0, 255, 255),
        2,
    )
    (out / "fit.json").write_text(json.dumps(r, indent=2))
    cv2.imwrite(str(out / "segmented.jpg"), im[150:570, 400:1080])
