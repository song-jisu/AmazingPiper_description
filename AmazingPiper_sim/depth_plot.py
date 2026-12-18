from depth_audit import cv2, json, np, out
from movie import Image, ImageDraw, grey, label, mint, navy, white

report = json.loads((out / "report.json").read_text())
im = Image.new("RGB", (1190, 920), navy)
draw = ImageDraw.Draw(im)
label(draw, (36, 26), "D435i   /   주황색 큐브의 깊이 측정", 30, white, True)
label(
    draw,
    (38, 79),
    "RGB 1280 × 720 고정    ·    깊이 영상 30장 중앙값    ·    동일 영역 확대",
    19,
    grey,
)
for i, s in enumerate(["RGB와 SAM 경계", "깊이 유효 여부", "윤곽 모델 대비 깊이 차이"]):
    label(draw, (197 + i * 330, 135), s, 21, white, True)
for j, name in enumerate(["1280", "848"]):
    y = 181 + 322 * j
    f = np.load(out / f"{name}_roi.npz")
    row = report[name]["cubes"]["orange"]
    mask = f["mask"]
    label(draw, (24, y + 25), "깊이 영상", 18, grey)
    label(draw, (24, y + 62), ["1280 × 720", "848 × 480"][j], 21, white, True)
    label(draw, (24, y + 144), "윗면 유효율", 18, grey)
    label(
        draw,
        (24, y + 179),
        f"{row['faces']['top']['coverage'] * 100:.1f}%",
        30,
        mint,
        True,
    )
    roi = np.s_[10:90, 10:90]
    good = f["depth"] > 0.1
    valid = np.where(good[:, :, None], [32, 151, 153], [39, 50, 72]).astype("uint8")
    error = np.zeros_like(valid) + [21, 37, 52]
    error[mask & ~good] = [54, 67, 89]
    error[mask & good] = [75, 217, 174]
    error[mask & good & (abs(f["err"]) >= 5)] = [255, 185, 81]
    error[mask & good & (abs(f["err"]) >= 10)] = [225, 88, 101]
    for k, a in enumerate([f["rgb"][:, :, ::-1], valid, error]):
        tile = Image.fromarray(a[roi].astype("uint8")).resize(
            (300, 300), Image.Resampling.NEAREST
        )
        if k < 2:
            line = ImageDraw.Draw(tile)
            for c in cv2.findContours(
                mask[roi].astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]:
                points = [tuple(v * 3.75 + 1.875) for v in c[:, 0]]
                line.line(points + points[:1], fill=mint if k == 0 else white, width=2)
        im.paste(tile, (196 + k * 330, y))
for k, (s, col) in enumerate(
    [
        ("깊이 없음", "#364359"),
        ("5 mm 미만", "#4bd9ae"),
        ("5~10 mm", "#ffb951"),
        ("10 mm 이상", "#e15865"),
    ]
):
    x = 195 + k * 237
    draw.rectangle([x, 854, x + 22, 876], fill=col)
    label(draw, (x + 34, 854), s, 18, white)
im.save(out / "audit.png")
