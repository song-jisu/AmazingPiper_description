from camera_hd import frames
import cv2, struct, sys

g = frames()
try:
    for f in g:
        if f["q"] is None:
            continue
        ok, b = cv2.imencode(".jpg", f["rgb"], [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            sys.stdout.buffer.write(
                struct.pack("!I16s6d", len(b), f["serial"].encode(), *f["q"])
                + b.tobytes()
            )
            sys.stdout.buffer.flush()
finally:
    g.close()
