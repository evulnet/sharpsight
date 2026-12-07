"""Draws Sharpsight's icon: a play triangle on a deep blue-to-teal tile, with a spark for
the enhancing. Writes sharpsight/assets/icon.png (256) and icon.ico (16 to 256), and the Store's logos
(packaging/msix/store/store-logo-300.png and -1080.png).
Run from the repo root: python3 scripts/make-icon.py"""
from PIL import Image, ImageDraw, ImageFilter

S = 1024  # drawn big, then scaled down


def tile():
    grad = Image.new("RGB", (S, S))
    top, bottom = (40, 44, 120), (0, 150, 170)
    px = grad.load()
    for y in range(S):
        for x in range(S):
            t = (x * 0.35 + y * 0.65) / S
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(top, bottom))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((40, 40, S - 40, S - 40), radius=200, fill=255)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)
    return img


def draw():
    img = tile()
    d = ImageDraw.Draw(img)
    # Play triangle, a touch left of centre so it looks centred; soft shadow under it.
    tri = [(330, 250), (330, 774), (770, 512)]
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).polygon([(x + 14, y + 22) for x, y in tri], fill=(0, 0, 30, 110))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(24)))
    d = ImageDraw.Draw(img)
    d.polygon(tri, fill=(250, 252, 255, 255))
    # A four-pointed spark, top right.
    cx, cy, r, w = 770, 250, 150, 34
    spark = [(cx, cy - r), (cx + w, cy - w), (cx + r, cy), (cx + w, cy + w),
             (cx, cy + r), (cx - w, cy + w), (cx - r, cy), (cx - w, cy - w)]
    d.polygon(spark, fill=(255, 214, 90, 255))
    return img


img = draw()
img.resize((256, 256), Image.LANCZOS).save("sharpsight/assets/icon.png")
img.resize((256, 256), Image.LANCZOS).save(
    "sharpsight/assets/icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
# The Microsoft Store's logos (1:1 box art), from the full-size drawing.
for side in (300, 1080):
    img.resize((side, side), Image.LANCZOS).save(f"packaging/msix/store/store-logo-{side}.png")
img.resize((64, 64), Image.LANCZOS).save("/tmp/occl/icon64.png")
img.resize((16, 16), Image.LANCZOS).resize((64, 64), Image.NEAREST).save("/tmp/occl/icon16.png")
