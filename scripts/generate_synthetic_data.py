"""
Generate synthetic road damage images for CI testing.
Produces:
  crack/   — grey textured images with dark diagonal lines (simulate cracks)
  pothole/ — grey images with dark circular patches (simulate potholes)

No real dataset download needed for unit tests and CI.

Usage:
    python scripts/generate_synthetic_data.py --output_dir data/raw --per_class 50
"""
import argparse, random
from pathlib import Path
from PIL import Image, ImageDraw


def make_crack_image(size=256, seed=0):
    """Grey road surface with random dark diagonal crack lines."""
    rng = random.Random(seed)
    base_color = rng.randint(140, 180)
    img = Image.new("RGB", (size, size), (base_color, base_color, base_color))
    draw = ImageDraw.Draw(img)
    # Add road texture noise
    for _ in range(300):
        x, y = rng.randint(0, size-1), rng.randint(0, size-1)
        c = base_color + rng.randint(-20, 20)
        draw.point((x, y), fill=(c, c, c))
    # Draw crack lines
    for _ in range(rng.randint(2, 5)):
        x0, y0 = rng.randint(0, size), rng.randint(0, size)
        for _ in range(rng.randint(5, 15)):
            x1 = x0 + rng.randint(-20, 20)
            y1 = y0 + rng.randint(-20, 20)
            draw.line([(x0, y0), (x1, y1)], fill=(20, 20, 20), width=rng.randint(1, 3))
            x0, y0 = x1, y1
    return img


def make_pothole_image(size=256, seed=0):
    """Grey road surface with dark circular/oval pothole patches."""
    rng = random.Random(seed)
    base_color = rng.randint(140, 180)
    img = Image.new("RGB", (size, size), (base_color, base_color, base_color))
    draw = ImageDraw.Draw(img)
    # Road texture
    for _ in range(300):
        x, y = rng.randint(0, size-1), rng.randint(0, size-1)
        c = base_color + rng.randint(-20, 20)
        draw.point((x, y), fill=(c, c, c))
    # Draw potholes
    for _ in range(rng.randint(1, 3)):
        x0 = rng.randint(20, size-80)
        y0 = rng.randint(20, size-80)
        w  = rng.randint(30, 80)
        h  = rng.randint(20, 60)
        dark = rng.randint(15, 50)
        draw.ellipse([x0, y0, x0+w, y0+h], fill=(dark, dark, dark))
        # Shadow rim
        draw.ellipse([x0-3, y0-3, x0+w+3, y0+h+3], outline=(80, 80, 80), width=2)
    return img


def main(args):
    out = Path(args.output_dir)
    (out / "crack").mkdir(parents=True, exist_ok=True)
    (out / "pothole").mkdir(parents=True, exist_ok=True)
    for i in range(args.per_class):
        make_crack_image(args.size, seed=i).save(out / "crack" / f"crack_{i:04d}.jpg")
        make_pothole_image(args.size, seed=1000+i).save(out / "pothole" / f"pothole_{i:04d}.jpg")
    print(f"Generated {args.per_class} crack + {args.per_class} pothole images → {out}")
    print(f"  crack/   : {args.per_class} images")
    print(f"  pothole/ : {args.per_class} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic road damage images")
    ap.add_argument("--output_dir", default="data/raw", help="Output root directory")
    ap.add_argument("--per_class", type=int, default=50, help="Images per class")
    ap.add_argument("--size", type=int, default=256, help="Image size (square)")
    main(ap.parse_args())
