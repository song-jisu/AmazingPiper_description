import cv2, numpy as np, json, model, vision
from pathlib import Path

out = Path("results/rviz")
f = dict(np.load(out / "new.npz"))
f["serial"] = str(f["serial"])


def measured(q, hand):
    # Display the encoder readings even outside command limits.
    h = model.HandKinematics(model.ROOT / "config/hand_kinematics.json")
    values, info = h.solve({})
    assert info["converged"]
    values.update(zip(model.arm_names, q, strict=True))
    return model.visual_cloud(model.visual_tree(values))


previous = [out / "calibration.json", Path("results/pick/calibration.json")]
prev = next((json.loads(p.read_text()) for p in previous if p.exists()), {})
prior = np.array(prev["T_base_cam"]) if prev.get("serial") == f["serial"] else None
c, im = vision.fit(f, cloud_fn=measured, prior=prior)
print(c)
cv2.imwrite(str(out / "overlay.jpg"), im)
if not c["candidate_passed"]:
    raise SystemExit("Registration failed")
(out / "calibration.json").write_text(json.dumps(c, indent=2))
(out / "new.npz").replace(out / "snapshot.npz")
