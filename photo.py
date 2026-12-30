"""Find and read every handwritten digit in a photo of a page.

Steps: flatten the lighting, separate ink from paper, find each digit, turn it into
an MNIST-style 28x28 image, classify it, then group digits into numbers and lines.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

from preprocessing import centre

MAX_SIDE = 1600   # larger photos are shrunk to this
SURE = 0.80       # digits below this confidence are flagged for checking


@dataclass
class Digit:
    box: tuple          # left, top, right, bottom in the prepared photo
    image: np.ndarray   # the 28x28 image the model receives
    value: int = -1
    confidence: float = 0.0


def load_photo(file):
    """Open a photo the right way up and at a sensible size."""
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    photo.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return photo


def ink_map(photo):
    """Return how dark each pixel is compared with the paper around it (0 to 1)."""
    grey = np.asarray(photo.convert("L"), dtype="float32")
    grey = ndimage.gaussian_filter(grey, 0.8)

    # The paper's brightness around each pixel, estimated on a small copy for speed
    small = np.asarray(Image.fromarray(grey).reduce(max(1, round(max(grey.shape) / 200))))
    paper = ndimage.median_filter(small, size=21, mode="nearest")
    # Light ink on a dark board: turn it into dark ink on light paper
    if ((small - paper) ** 3).sum() > 0:
        grey, paper = 255 - grey, 255 - paper
    paper = ndimage.gaussian_filter(paper, 2)
    paper = ndimage.zoom(paper, np.array(grey.shape) / paper.shape, order=1)
    return np.clip(1 - grey / np.maximum(paper, 20), 0, 1)


def otsu(values):
    """The threshold that best splits the values into two groups."""
    counts, edges = np.histogram(values, bins=128, range=(0, 1))
    middles = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(counts)
    above = below[-1] - below
    sums = np.cumsum(counts * middles)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = below * above * (sums / below - (sums[-1] - sums) / above) ** 2
    return middles[np.nanargmax(spread)]


def remove_ruled_lines(mask):
    """Erase the printed lines of a notebook page, even if the page is slightly tilted."""
    height, width = mask.shape
    length = width // 8
    thick = ndimage.binary_dilation(mask, np.ones((3, 1)))
    lines = np.zeros_like(mask)
    rows, cols = np.indices(mask.shape)
    for slope in np.arange(-0.08, 0.081, 0.01):
        # Slant the picture so lines with this slope become level, then keep only long runs
        shift = np.round(slope * (np.arange(width) - width / 2)).astype(int)
        level = thick[np.clip(rows + shift, 0, height - 1), cols]
        level = ndimage.minimum_filter1d(level.astype("uint8"), length, axis=1, mode="constant")
        if level.any():
            level = ndimage.maximum_filter1d(level, length, axis=1, origin=-1 + length % 2) > 0
            lines |= level[np.clip(rows - shift, 0, height - 1), cols]
    if not lines.any():
        return mask
    lines = ndimage.binary_dilation(lines, np.ones((3, 1)))
    # Keep ink that carries on above and below the line: that is a digit crossing it
    tall = ndimage.binary_opening(mask, np.ones((max(9, height // 90), 1)))
    return mask & (~lines | tall)


def ink_mask(ink):
    noise = 1.4826 * np.median(np.abs(ink - np.median(ink)))
    floor = max(0.10, np.median(ink) + 5 * noise)
    candidates = ink[ink > floor]
    if candidates.size < 30:
        return np.zeros(ink.shape, dtype=bool)
    # Split pen strokes from fainter marks such as ruled lines, without losing stroke edges
    threshold = max(floor, min(otsu(candidates), 0.5 * np.percentile(candidates, 98)))
    return remove_ruled_lines(ink > threshold)


def find_pieces(mask):
    """Return [labels, box] for each blob that could be a digit."""
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    height, width = mask.shape
    pieces = []
    for number, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        h, w = rows.stop - rows.start, cols.stop - cols.start
        touches_edge = rows.start == 0 or cols.start == 0 or rows.stop == height or cols.stop == width
        if touches_edge or max(h, w) < 8 or h > 0.9 * height:
            continue
        pieces.append([{number}, (cols.start, rows.start, cols.stop, rows.stop)])
    if not pieces:
        return labels, []

    # Typical digit height, ignoring specks
    heights = np.array([p[1][3] - p[1][1] for p in pieces])
    typical = np.median(heights[heights >= 0.4 * np.percentile(heights, 90)])

    pieces = join_broken(pieces, typical)
    kept = []
    for numbers, (x0, y0, x1, y1) in pieces:
        h, w = y1 - y0, x1 - x0
        if 0.45 * typical <= h <= 2.5 * typical and w <= 6 * typical and h >= 12:
            kept.append([numbers, (x0, y0, x1, y1)])
    return labels, kept


def join_broken(pieces, typical):
    """Join parts of one digit, such as the loose top bar of a 5."""
    joined = True
    while joined:
        joined = False
        for i, (numbers, a) in enumerate(pieces):
            for j, (others, b) in enumerate(pieces):
                if i == j:
                    continue
                size = max(b[2] - b[0], b[3] - b[1])
                if (b[3] - b[1]) > 0.6 * typical or size < 0.15 * typical:
                    continue   # b must be a small part, but not a speck
                overlap = min(a[2], b[2]) - max(a[0], b[0])
                gap = max(a[1], b[1]) - min(a[3], b[3])
                beside = max(a[0], b[0]) - min(a[2], b[2])
                box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                above = overlap > 0.4 * (b[2] - b[0]) and gap < 0.2 * typical
                touching = beside < 0.1 * typical and gap < 0
                # The bar of a 5 can sit up and to the right of the rest of it
                bar = (b[2] - b[0] > 1.5 * (b[3] - b[1]) and -0.1 * typical < b[0] - a[2] < 0.3 * typical
                       and abs((b[1] + b[3]) / 2 - a[1]) < 0.3 * typical)
                if (above or touching or bar) and box[3] - box[1] <= 1.4 * typical:
                    pieces[i] = [numbers | others, box]
                    del pieces[j]
                    joined = True
                    break
            if joined:
                break
    return pieces


def to_mnist(ink, mask):
    """Turn one cropped digit into a 28x28 image with MNIST-like stroke thickness."""
    rows, cols = np.where(mask)
    ink, mask = (a[rows.min():rows.max() + 1, cols.min():cols.max() + 1] for a in (ink, mask))
    size = max(mask.shape)
    scale = 200 / size
    big = Image.fromarray((mask * 255).astype("uint8")).resize(
        (max(1, round(mask.shape[1] * scale)), max(1, round(mask.shape[0] * scale))),
        Image.Resampling.BICUBIC)
    shape = np.pad(np.asarray(big) > 127, 30)

    # MNIST strokes are roughly a tenth of the digit's size. Thicken thin pens to match.
    inside = ndimage.distance_transform_edt(shape)
    ridge = inside[(inside == ndimage.maximum_filter(inside, 5)) & (inside > 0)]
    stroke = 2 * np.median(ridge) if ridge.size else 0
    grow = np.clip((22 - stroke) / 2, 0, 10)
    if grow >= 1:
        shape = ndimage.distance_transform_edt(~shape) <= grow
    return centre((shape * 255).astype("uint8"))


def split_touching(ink, mask, box, predict):
    """Cut a wide blob where that gives digits the model is surer about."""
    x0, y0, x1, y1 = box
    height, width = mask.shape
    whole = Digit(box, to_mnist(ink, mask))
    if width < 0.95 * height:
        return [whole]

    columns = ndimage.gaussian_filter1d(mask.sum(axis=0).astype(float), max(1, height * 0.02))
    best, best_score = [whole], float(predict(whole.image[np.newaxis]).max())
    if width > 2 * height:
        best_score = 0   # no single digit is this wide
    for parts in range(2, min(6, round(width / (0.35 * height))) + 1):
        cuts = [0]
        for k in range(1, parts):
            middle, reach = k * width / parts, 0.3 * width / parts
            low, high = int(middle - reach), int(middle + reach) + 1
            cuts.append(low + int(np.argmin(columns[low:high])))
        cuts.append(width)
        digits = []
        for left, right in zip(cuts, cuts[1:]):
            part = mask[:, left:right]
            if part.sum() < 20 or right - left < 3:
                break
            rows = np.where(part.any(axis=1))[0]
            if np.ptp(rows) < 0.45 * height:
                break
            digits.append(Digit((x0 + left, y0 + rows.min(), x0 + right, y0 + rows.max() + 1),
                                to_mnist(ink[:, left:right], part)))
        if len(digits) < parts:
            continue
        # Touching digits meet at one point. A cut through two strokes goes through a 0 or 8.
        strokes = [ndimage.label(mask[:, cut])[1] for cut in cuts[1:-1]]
        if width <= 2 * height and max(strokes) > 1:
            continue
        score = float(predict(np.stack([d.image for d in digits])).max(axis=1).min())
        if score > best_score + 0.05:
            best, best_score = digits, score
    return best


def group_lines(digits):
    """Sort digits into lines (top to bottom), each a list of numbers (left to right)."""
    if not digits:
        return []
    typical = np.median([d.box[3] - d.box[1] for d in digits])

    # Follow each line from left to right, so a tilted page still works
    lines = []
    for digit in sorted(digits, key=lambda d: d.box[0]):
        middle = (digit.box[1] + digit.box[3]) / 2
        distances = [abs(middle - np.mean([(d.box[1] + d.box[3]) / 2 for d in line[-2:]]))
                     for line in lines]
        if distances and min(distances) < 0.6 * typical:
            lines[int(np.argmin(distances))].append(digit)
        else:
            lines.append([digit])
    lines.sort(key=lambda line: np.mean([d.box[1] + d.box[3] for d in line]))

    grouped = []
    for line in lines:
        numbers = [[line[0]]]
        for previous, digit in zip(line, line[1:]):
            if digit.box[0] - previous.box[2] > 0.6 * typical:
                numbers.append([])
            numbers[-1].append(digit)
        grouped.append(numbers)
    return grouped


def read_photo(photo, predict):
    """Read a photo. `predict` maps (N, 28, 28) images to (N, 10) probabilities.

    Returns lines of numbers, where each number is a list of Digits.
    """
    ink = ink_map(photo)
    labels, pieces = find_pieces(ink_mask(ink))
    digits = []
    for numbers, box in pieces:
        x0, y0, x1, y1 = box
        mask = np.isin(labels[y0:y1, x0:x1], list(numbers))
        digits += split_touching(ink[y0:y1, x0:x1], mask, box, predict)
    if digits:
        for digit, probs in zip(digits, predict(np.stack([d.image for d in digits]))):
            digit.value, digit.confidence = int(probs.argmax()), float(probs.max())
    return group_lines(digits)


def annotate(photo, lines):
    """Draw a box and the predicted value on every digit."""
    marked = photo.copy()
    draw = ImageDraw.Draw(marked)
    thickness = max(2, max(photo.size) // 500)
    for digit in (d for line in lines for number in line for d in number):
        colour = "#1a7f37" if digit.confidence >= SURE else "#d1480b"
        x0, y0, x1, y1 = digit.box
        size = int(np.clip((y1 - y0) * 0.45, 16, 60))
        draw.rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), outline=colour, width=thickness)
        draw.text((x0 - 4, y0 - 6), str(digit.value), fill=colour, anchor="lb",
                  font=ImageFont.load_default(size), stroke_width=2, stroke_fill="white")
    return marked
