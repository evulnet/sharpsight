"""Draws Sharpsight's icon: a play triangle on a deep blue-to-teal tile, with a spark for
the enhancing. Writes sharpsight/assets/icon.png (256) and icon.ico (16 to 256), and the Store's logos
(packaging/msix/store/: store-logo-300.png and -1080.png, and the 9:16 poster art).
Run from the repo root: python3 scripts/make-icon.py"""
import os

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


def poster(w, h, font):
    """The Store's 9:16 poster art: the icon over the tile's gradient, with the name."""
    from PIL import ImageFont

    grad = Image.new("RGB", (w, h))
    top, bottom = (40, 44, 120), (0, 150, 170)
    px = grad.load()
    for y in range(h):
        for x in range(w):
            t = (x * 0.35 * h / w + y * 0.65) / h
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(top, bottom))
    side = round(w * 0.62)
    icon = img.resize((side, side), Image.LANCZOS)
    out = grad.convert("RGBA")
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        ((w - side) // 2, round(h * 0.26) + side // 40, (w + side) // 2, round(h * 0.26) + side + side // 40),
        radius=side // 5, fill=(0, 0, 30, 90))
    out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(side // 25)))
    out.alpha_composite(icon, ((w - side) // 2, round(h * 0.26)))
    f = ImageFont.truetype(font, round(w * 0.13))
    d = ImageDraw.Draw(out)
    d.text((w // 2, round(h * 0.26) + side + round(h * 0.09)), "Sharpsight", font=f, fill=(255, 255, 255, 255),
           anchor="mm")
    return out.convert("RGB")


font = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
if os.path.exists(font):
    for w, h in ((720, 1080), (1440, 2160)):
        poster(w, h, font).save(f"packaging/msix/store/poster-{w}x{h}.png")
img.resize((64, 64), Image.LANCZOS).save("/tmp/occl/icon64.png")
img.resize((16, 16), Image.LANCZOS).resize((64, 64), Image.NEAREST).save("/tmp/occl/icon16.png")
