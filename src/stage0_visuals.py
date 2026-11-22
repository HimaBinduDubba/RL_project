"""Create Stage 0 audit figures and Markdown from the read-only audit JSON."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path("Indian Paintings_Final-20261120T062225Z-1-001/Indian Paintings_Final")
audit_path = Path("results/stage0_audit.json")
text = audit_path.read_text(encoding="utf-8").removesuffix(chr(92) + "n")
audit = json.loads(text)
classes = sorted(p for p in root.iterdir() if p.is_dir())
fig = Path("results/figures")
fig.mkdir(parents=True, exist_ok=True)
font = ImageFont.load_default()

# Class histogram
w, h = 1400, 760
im = Image.new("RGB", (w, h), "white")
d = ImageDraw.Draw(im)
d.text((50, 25), "Top-level image count by class", fill="black", font=font)
left, top, bottom = 120, 90, 660
bar_w = 70
counts = audit["class_counts"]
max_count = max(counts.values())
for i, folder in enumerate(classes):
    count = counts[folder.name]
    x = left + i * 88
    bh = int((bottom - top - 40) * count / max_count)
    d.rectangle((x, bottom - bh, x + bar_w, bottom), fill=(55, 105, 155))
    d.text((x + 20, bottom - bh - 20), str(count), fill="black", font=font)
    label = folder.name
    d.text((x - 5, bottom + 12), label, fill="black", font=font)
d.line((left - 10, bottom, w - 45, bottom), fill="black", width=2)
im.save(fig / "class_histogram.png")

# Sample grid: five direct images per top-level class
cell_w, cell_h, thumb = 180, 150, 140
im = Image.new("RGB", (cell_w * 5, cell_h * len(classes)), "white")
d = ImageDraw.Draw(im)
for row, folder in enumerate(classes):
    samples = sorted(p for p in folder.iterdir() if p.is_file())[:5]
    for col, path in enumerate(samples):
        try:
            with Image.open(path) as src:
                tile = src.convert("RGB")
                tile.thumbnail((thumb, 112), Image.Resampling.LANCZOS)
            x, y = col * cell_w, row * cell_h
            im.paste(tile, (x + (thumb - tile.width) // 2, y))
            d.text((x + 4, y + 116), f"{folder.name}: {path.name[:20]}", fill="black", font=font)
        except Exception as exc:
            d.text((col * cell_w + 4, row * cell_h + 4), f"ERROR: {exc}", fill="red", font=font)
im.save(fig / "sample_grid.png")

# Image size scatter (top-level labeled files only)
points = []
mode_counts = {}
resolution_counts = {}
for folder in classes:
    for path in folder.iterdir():
        if path.is_file():
            try:
                with Image.open(path) as src:
                    points.append((src.width, src.height))
                    mode_counts[src.mode] = mode_counts.get(src.mode, 0) + 1
                    key = f"{src.width}x{src.height}"
                    resolution_counts[key] = resolution_counts.get(key, 0) + 1
            except Exception:
                pass
im = Image.new("RGB", (1200, 800), "white")
d = ImageDraw.Draw(im)
d.text((35, 20), "Image dimensions by file (top-level class files)", fill="black", font=font)
min_x, max_x = min(x for x, _ in points), max(x for x, _ in points)
min_y, max_y = min(y for _, y in points), max(y for _, y in points)
def sx(x): return 80 + int((x - min_x) / max(1, max_x - min_x) * 1060)
def sy(y): return 730 - int((y - min_y) / max(1, max_y - min_y) * 650)
for x, y in points:
    px, py = sx(x), sy(y)
    d.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(45, 115, 170))
d.line((80, 730, 1140, 730), fill="black", width=2)
d.line((80, 80, 80, 730), fill="black", width=2)
d.text((530, 755), "Width (pixels)", fill="black", font=font)
d.text((8, 65), "Height", fill="black", font=font)
d.text((90, 90), f"{len(points)} images; width {min_x}-{max_x}, height {min_y}-{max_y}", fill="black", font=font)
im.save(fig / "image_size_scatter.png")

class_summary = ", ".join("{}={}".format(c.name, audit["class_counts"][c.name]) for c in classes)
report = [
    "# Stage 0: Dataset audit", "",
    f"Dataset root: `{root.resolve()}`", "",
    f"Total files discovered recursively: {audit['total_files']}",
    f"Top-level classes: {len(classes)}; direct images per class: {class_summary}.",
    f"Filename extensions: {audit['formats_by_extension']}",
    f"Detected formats by content: {audit['actual_image_formats']}",
    f"Top-level image modes: {mode_counts}.",
    f"Top-level aspect-ratio range: {min(x/y for x, y in points):.3f} to {max(x/y for x, y in points):.3f}; distinct resolutions: {len(resolution_counts)}.",
    f"Corrupt/unreadable files: {len(audit['corrupt_files'])}; non-images: {len(audit['non_image_files'])}.",
    f"Exact duplicate groups (hash): {len(audit['exact_duplicate_groups'])}.",
    f"Exploratory pHash pairs at Hamming distance <=8: {len(audit['phash_near_duplicate_pairs_hamming_le_8'])}; Stage 1 uses the specification threshold <=5.",
    f"Existing split files: {len(audit['existing_split_files'])}.",
    f"Files nested below a top-level class directory: {len(audit['nested_files_outside_class_root'])}.",
    "GPU status: not verified. PyTorch and nvidia-smi are unavailable in this environment; Windows GPU inventory access was denied.",
    "", "## Dataset layout finding", "",
    "Twenty-six files are nested under `gond/Indian Paintings/warli/`. Twenty-five have an exact duplicate in the top-level Warli folder. One file (`warli_1752801688361.jpg`) has no exact or pHash match in the scan and has conflicting path context (`gond` ancestor, `warli` leaf folder/name). Stage 1 is paused pending label confirmation for that file.",
    "", "## Outputs", "",
    "- `results/figures/class_histogram.png`",
    "- `results/figures/sample_grid.png` (five direct-folder examples per class)",
    "- `results/figures/image_size_scatter.png`",
    "- `results/stage0_audit.json` (file-level audit and duplicate groups)",
]
Path("results/stage0_dataset_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Wrote audit report and figures for {len(points)} top-level images")
