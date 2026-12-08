"""
Library of image processing functions collected from the CPE-645 Versailles
test notebooks.

Unified format
--------------
Every processing function takes a list of PIL.Image.Image objects and returns a
new list of PIL.Image.Image objects (the input list is not modified).
Display functions take the same lists and draw them with matplotlib.

Disclaimer
----------
This library was created largely via LLM. It was instructed to package all
of the operations performed in our individual experiments as functions with
a consistent datatype used as parameters and return values. Hopefully this 
is a reasonable use as outlined in the generative AI policy in the syllabus.
This file contains many redundant functions which are not used in the final pipeline,
as it displays the full pallette of functions we have experimented with in this
project.

Sources
-------
atif_experiments_A1_stain.ipynb      -> crop, remove_stains, dark pixel display
Atif_experiments_A2_lineweight.ipynb -> intensity_slice, intensity_slice_band, profiles
Atif_experiments_C3_noise.ipynb      -> crop_fraction, median / gaussian filters
color_correction.ipynb               -> histogram matching, red_pop LUT, HSV
process_image.ipynb                  -> threshold, straighten, otsu
"""

import colorsys
import warnings
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from skimage import color, filters, morphology
from skimage.exposure import match_histograms


# =============================================================================
# Loading / saving
# =============================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Reference scan for histogram matching: other scans are adjusted to look like 0282
REFERENCE_PATH = Path("./unprocessed/FRAN_0124_0282_L.jpg")


def list_filenames(in_dir="./unprocessed"):
    """process_image.ipynb cell 1. Returns the sorted image filenames in in_dir."""
    in_dir = Path(in_dir)
    filenames = sorted(
        p.name for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return filenames


def load_images(in_dir="./unprocessed", filenames=None, img_ids=None):
    """color_correction.ipynb cell 3 / process_image.ipynb cell 1.
    Load by img_ids ("0282" -> FRAN_0124_0282_L.jpg), by filenames, or every image in in_dir."""
    in_dir = Path(in_dir)
    images = []
    if img_ids is not None:
        for id in img_ids:
            images.append(Image.open(in_dir / f"FRAN_0124_{id}_L.jpg"))
        return images
    if filenames is None:
        filenames = list_filenames(in_dir)
    for name in filenames:
        images.append(Image.open(in_dir / name))
    return images


def save_images(images, out_dir, filenames):
    """process_image.ipynb cell 2 (save step)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for bw, name in zip(images, filenames):
        bw.save(out_dir / name)  # same name, different folder


# =============================================================================
# Basic operations
# =============================================================================

def grayscale(images):
    """Convert to 8-bit grayscale ("L"). Used throughout the notebooks."""
    return [img.convert("L") for img in images]


def crop(images, box):
    """A1 cell 2 / A2 cell 2. box = (left, upper, right, lower) in pixels,
    e.g. A1 (100,4000,1000,6000), A2 (3400,5160,4600,5200)."""
    return [img.crop(box) for img in images]


def crop_fraction(images, box=(0.20, 0.58, 0.50, 0.82)):
    """C3 cell 1. box = (x1, y1, x2, y2) as fractions of width / height."""
    results = []
    for img in images:
        w, h = img.size

        x1, y1 = int(w * box[0]), int(h * box[1])
        x2, y2 = int(w * box[2]), int(h * box[3])

        crop_c3 = img.crop((x1, y1, x2, y2))
        results.append(crop_c3)
    return results


# =============================================================================
# A1 - Stains (atif_experiments_A1_stain.ipynb)
# =============================================================================

def remove_stains(images):
    """A1 cells 6-7. Replace pixels darker than 210 with the median background RGB."""
    results = []
    for region in images:
        gray = np.array(region.convert("L"))
        rgb = np.array(region.convert("RGB"))
        background = np.median(rgb[gray >= 210], axis=0).astype(np.uint8)
        print("Estimated background RGB:", background)
        restored = rgb.copy()
        restored[gray < 210] = background
        results.append(Image.fromarray(restored))
    return results


def dark_pixel_mask(images):
    """A1 cell 4. Returns the (inverted) mask of pixels below 210 as images."""
    results = []
    for region in images:
        gray = np.array(region.convert("L"))
        dark_pixels = gray < 210
        results.append(Image.fromarray(~dark_pixels))
    return results


# =============================================================================
# A2 - Lineweight (Atif_experiments_A2_lineweight.ipynb)
# =============================================================================

def intensity_slice(images):
    """A2 cell 7. Intensities 165-190 are set to 140 across the whole image."""
    results = []
    for region in images:
        gray = np.array(region.convert("L"))
        processed = gray.copy()
        mask = (gray >= 165) & (gray <= 190)
        processed[mask] = 140
        results.append(Image.fromarray(processed))
    return results


def intensity_slice_band(images):
    """A2 cell 8. Same slicing, restricted to rows 7-13."""
    results = []
    for region in images:
        gray = np.array(region.convert("L"))
        processed_local = gray.copy()
        band = processed_local[7:13, :]
        mask = (band >= 165) & (band <= 190)
        band[mask] = 140
        results.append(Image.fromarray(processed_local))
    return results


# =============================================================================
# C3 - Noise (Atif_experiments_C3_noise.ipynb)
# =============================================================================

def enhance_contrast(images):
    """C3 cell 2. Grayscale + contrast x3 (for inspection)."""
    results = []
    for crop_c3 in images:
        gray_c3 = ImageOps.grayscale(crop_c3)
        enhanced_c3 = ImageEnhance.Contrast(gray_c3).enhance(3)
        results.append(enhanced_c3)
    return results


def median_filter_pil(images):
    """C3 cell 3. PIL 5x5 median filter."""
    return [crop_c3.filter(ImageFilter.MedianFilter(size=5)) for crop_c3 in images]


def gaussian_blur(images):
    """C3 cell 3. PIL Gaussian blur, radius 3."""
    return [crop_c3.filter(ImageFilter.GaussianBlur(radius=3)) for crop_c3 in images]


# =============================================================================
# Color correction (color_correction.ipynb)
# =============================================================================

def match_histograms_rgb(images, reference=None):
    """color_correction cell 6. Per-channel RGB histogram matching to reference
    (defaults to image 0282, loaded from REFERENCE_PATH)."""
    if reference is None:
        reference = Image.open(REFERENCE_PATH)
    reference = np.asarray(reference.convert("RGB"))
    mimages = []

    for img in images: # "match_histograms" is the important part
        mimages.append(Image.fromarray(match_histograms(np.asarray(img.convert("RGB")), reference, channel_axis=-1).clip(0, 255).astype(np.uint8)))
    return mimages

def match_histograms_channel(images, channel, reference=None):
    """Histogram-match a single RGB channel ("R", "G" or "B") to the same
    channel of reference (defaults to images[0]); the other two channels are
    left untouched. Returns RGB images."""
    if reference is None:
        reference = images[0]
    c = "RGB".index(channel)
    reference = np.asarray(reference.convert("RGB"))[..., c]
    mimages = []

    for img in images:
        rgb = np.array(img.convert("RGB"))
        rgb[..., c] = match_histograms(rgb[..., c], reference).clip(0, 255).astype(np.uint8)
        mimages.append(Image.fromarray(rgb))
    return mimages

def get_channel(images, channel):
    """color_correction cells 9 / 11. channel = "R", "G" or "B"."""
    return [img.convert("RGB").getchannel(channel) for img in images]


def red_minus_green(images):
    """color_correction cell 13. R - G, clipped to 0-255."""
    mimages_red = [img.convert("RGB").getchannel("R") for img in images]
    mimages_green = [img.convert("RGB").getchannel("G") for img in images]
    mimages_sub = [
        Image.fromarray(
            np.clip(np.asarray(r, dtype=np.int16) - np.asarray(b, dtype=np.int16), 0, 255)
            .astype(np.uint8)
        )
        for r, b in zip(mimages_red, mimages_green)
    ]
    return mimages_sub


# Make LUT function
# I poked at the numbers a bit depending on result
def red_pop(r, g, b):
    if r - g > 0.25: #  Raising this threshold lowers red sensitivity
        return (1.0, 0.0, 0.0)  # red
    elif g < 0.3:    #  Raising this threshold raises black sensitivity
        return (0.0, 0.0, 0.0)  # black
    return (1.0, 1.0, 1.0)      # white


def make_red_pop_lut():
    """color_correction cell 15."""
    lut = ImageFilter.Color3DLUT.generate(50, red_pop) # The constant is like our resolution here
    return lut


def apply_red_pop(images):
    """color_correction cell 17. Recolor to red / black / white with the red_pop LUT."""
    lut = make_red_pop_lut()
    cc_images = []

    for img in images:
        cc_images.append(img.convert("RGB").filter(lut))
    return cc_images


# HSV version of red_pop: decides red / black / white using colour (hue) instead of R - G.
# Use it after match_histograms_hsv, NOT after match_histograms_rgb - the RGB version
# shifts paper and stains towards red, and this rule would then call them red.
# Colours measured on 3365 / 0282 (after HSV matching):
#   red/pink ink    hue 2..18 deg, saturation 0.45-0.70
#   stains/creases  hue 29..43 deg (yellow-brown)
#   paper           hue 36..42 deg, saturation ~0.18, brightness ~0.86
def red_pop_hsv(r, g, b):
    # Convert the colour to hue (which colour), saturation (how strong), value (how bright)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    # Hue as an angle around the colour wheel: 0 = red, pinks just below 0, yellows ~+60
    hue = h * 360 if h * 360 <= 180 else h * 360 - 360

    # Red: colour close to red, strong enough colour, and not almost black
    # (in near-black pixels the hue is just noise)
    if abs(hue) < 20 and s > 0.4 and v > 0.1:
        return (1.0, 0.0, 0.0)  # red

    # Black: anything dark that is not red
    elif v < 0.5:
        return (0.0, 0.0, 0.0)  # black

    # Everything else is paper
    return (1.0, 1.0, 1.0)      # white


def make_red_pop_hsv_lut():
    """Pre-compute red_pop_hsv for a 50x50x50 grid of colours (a lookup table),
    so it doesn't have to run on every pixel. Same idea as make_red_pop_lut."""
    return ImageFilter.Color3DLUT.generate(50, red_pop_hsv)


def apply_red_pop_hsv(images):
    """Turn every pixel red, black or white using the HSV rule above.
    Replaces apply_red_pop. Run it after match_histograms_hsv."""
    lut = make_red_pop_hsv_lut()
    return [img.convert("RGB").filter(lut) for img in images]  # look up each pixel's colour in the table


def make_gradient():
    """color_correction cell 15. Red/green gradient test image (returned as a list of one)."""
    # Making a gradient image to show it on

    h, w = 256, 256
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)[:, None]

    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = x          # red channel
    rgb[..., 1] = y          # blue channel

    grad = Image.fromarray((rgb * 255).astype(np.uint8))
    return [grad]


def median_filter(images):
    """color_correction cell 19. skimage 5x5 median, per RGB channel (needs RGB input)."""
    results = []
    # Median
    rect = morphology.footprint_rectangle((5, 5, 1)) # Extra dim for RGB
    for img in images:
        dull_schem = np.array(img)
        medi_schem = filters.median(dull_schem, rect)
        results.append(Image.fromarray(medi_schem))
    return results


def mode_filter(images):
    """color_correction cell 19. skimage 5x5 modal filter, per RGB channel (needs RGB input)."""
    results = []
    rect = morphology.footprint_rectangle((5, 5, 1)) # Extra dim for RGB
    for img in images:
        dull_schem = np.array(img)
        # this should do mode which I also want to try
        mode_schem = filters.rank.modal(dull_schem, rect)
        results.append(Image.fromarray(mode_schem))
    return results


def clean_black(images, min_size=250, hole_size=500):
    """C5 Morphological cleanup (from Pipeline B). Replaces mode_filter.
    "Morphological" = it works on the size and shape of the black areas, not their colour.

    Input:  red / black / white images (from apply_red_pop_hsv)
    Output: black / white images with only the black ink, after:
      - removing black specks smaller than min_size pixels (dust, paper grain)
      - filling white holes smaller than hole_size pixels (gaps inside walls)
    Red is left out here; recombine_colors (C6) puts it back."""
    results = []
    for img in images:
        pixels = np.asarray(img.convert("RGB"))

        # True where the pixel is black (red and white pixels have a bright channel)
        black = pixels.max(axis=2) < 128

        # Hide skimage's "parameter renamed" warning - the old names still work
        # and also work on older skimage versions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            # Delete black blobs that are too small to be real ink
            black = morphology.remove_small_objects(black, min_size=min_size, connectivity=2)
            # Fill small white gaps inside black areas
            black = morphology.remove_small_holes(black, area_threshold=hole_size, connectivity=2)

        out = np.full(pixels.shape, 255, np.uint8)  # start with an all-white image
        out[black] = (0, 0, 0)                      # paint the cleaned black ink
        results.append(Image.fromarray(out))
    return results


def recombine_colors(black_images, color_images):
    """C6 Color recombination (from Pipeline B): build the final red / black / white image.

    black_images: cleaned black ink (output of clean_black, C5)
    color_images: the red / black / white images from before clean_black (where the red comes from)
    Result: white paper, black ink on it, and red drawn on top."""
    results = []
    for black_img, color_img in zip(black_images, color_images):
        # Where the cleaned black ink is
        black = np.asarray(black_img.convert("RGB")).max(axis=2) < 128

        # Where the red is: red channel high, green channel low
        colors = np.asarray(color_img.convert("RGB"))
        red = (colors[..., 0] > 127) & (colors[..., 1] < 128)

        out = np.full(colors.shape, 255, np.uint8)  # start with an all-white image
        out[black] = (0, 0, 0)                      # add the black ink
        out[red] = (255, 0, 0)                      # add red last, so it wins where it overlaps black
        results.append(Image.fromarray(out))
    return results


def hsv_channel(images, channel):
    """color_correction cell 22-23. channel 0 = H, 1 = S, 2 = V.
    Returned as 32-bit float ("F") images with values 0-1."""
    himages = []
    for img in images:
        hsv = color.rgb2hsv(np.asarray(img.convert("RGB")))
        himages.append(Image.fromarray(hsv[..., channel].astype(np.float32)))
    return himages


def hsv_match_histograms(images, reference=None, channel=None):
    """color_correction cell 22. Match S and V to reference (defaults to images[0]),
    leaving H alone. channel=None returns RGB images; 0/1/2 returns that HSV
    channel of the matched result as "F" images (values 0-1)."""
    if reference is None:
        reference = images[0]
    # We don't got HSI, you get HSV and like it
    # Apparently V is max(r, g, b) as opposed to average.
    reference = color.rgb2hsv(np.asarray(reference.convert("RGB")))
    mhimages = []
    mhimages_rgb = []

    for img in images: # "match_histograms" is the important part
        hsv = color.rgb2hsv(np.asarray(img.convert("RGB")))
        hsv[..., 1:] = match_histograms(hsv[..., 1:], reference[..., 1:], channel_axis=-1)  # match only S and V, leave H alone
        mhimages.append(hsv)
        mhimages_rgb.append(Image.fromarray((color.hsv2rgb(hsv.clip(0, 1)) * 255).clip(0, 255).astype(np.uint8))) #rgb flavor
    if channel is None:
        return mhimages_rgb
    return [Image.fromarray(mhimage[..., channel].astype(np.float32)) for mhimage in mhimages]


def match_histograms_hsv(images, reference=None):
    """Make each scan's colour strength and brightness look like the reference
    scan (0282 by default), without changing which colour anything is.

    Works in HSV: H = hue (which colour), S = saturation (how strong), V = value (how bright).
    Only S and V are matched; H is kept, so beige paper stays beige and pink stays pink.
    (match_histograms_rgb stretches R, G and B separately, which shifts colours towards red.)
    Same idea as hsv_match_histograms, but uses OpenCV so it takes seconds instead of minutes.
    Returns RGB images."""
    if reference is None:
        reference = Image.open(REFERENCE_PATH)
    ref_hsv = cv2.cvtColor(np.asarray(reference.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)

    results = []
    for img in images:
        hsv = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)

        # Channel 1 = saturation, channel 2 = brightness; channel 0 (hue) is left alone
        for c in (1, 2):
            hsv[..., c] = match_histograms(hsv[..., c], ref_hsv[..., c]).clip(0, 255).astype(np.uint8)

        results.append(Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB_FULL)))  # back to RGB
    return results

def adaptive_color_restoration(images):
  """C4-C6 Adaptive thresholding, morphology and color recombination"""

  results = []

  for img in images:

    #C4 Adaptive Thresholding
    rgb = np.array(img.convert("RGB")) / 255.0
    gray = color.rgb2gray(rgb)

    # 5x5 median on the 2D grayscale array (not the list-based median_filter helper)
    smoothed = filters.median(gray, morphology.footprint_rectangle((5, 5)))

    local_threshold = filters.threshold_local(smoothed, block_size=301, offset=0.03)

    foreground_mask = smoothed < local_threshold

    #C5 Morphology
    cleaned_mask = morphology.remove_small_objects(foreground_mask, min_size=250, connectivity=2)

    filled_mask = morphology.remove_small_holes(cleaned_mask, area_threshold=500, connectivity=2)

    #C6 Color Recombination
    R = rgb[:, :, 0]
    G = rgb[:, :, 1]

    red_mask = (R-G) > 0.15
    black_mask = filled_mask & ~red_mask

    restored = np.ones_like(rgb)
    restored[black_mask] = [0, 0, 0]
    restored[red_mask] = [1, 0, 0]

    results.append(Image.fromarray((restored * 255).astype(np.uint8)))

  return results

# =============================================================================
# Threshold / straighten (process_image.ipynb)
# =============================================================================

# Threshold filter, picked by eyeballing it
THRESH = 160


def threshold(images, THRESH=THRESH):
    """process_image cell 2. Fixed black/white threshold."""
    results = []
    for img in images:
        bw = img.convert("L").point(lambda p: 255 if p > THRESH else 0)
        results.append(bw)
    return results


def estimate_tilt(images):
    """process_image cell 3, steps 1-2. Returns a list of tilt angles (degrees),
    one per image. Meant to be run on thresholded images."""
    angles = []
    for image in images:
        img = np.array(image.convert("L"))   # thresholded image
        h, w = img.shape

        # 1. Find edges, then long straight lines (at least 1/10 of the image width)
        edges = cv2.Canny(img, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi / 1800, w // 10)       # angle step 0.1°
        theta = np.empty(0) if lines is None else lines.reshape(-1, 2)[:, 1]

        # 2. How far each line is from flat or upright; the median is the image's tilt
        tilt = np.degrees(theta) % 90
        tilt = np.where(tilt > 45, tilt - 90, tilt)
        tilt = tilt[np.abs(tilt) < 5]                                 # ignore diagonals
        angles.append(float(np.median(tilt)) if len(tilt) else 0.0)
    return angles


def rotate(images, angles):
    """process_image cell 3, step 3 (also reused in cell 6). Output is grayscale."""
    results = []
    for i, (image, angle) in enumerate(zip(images, angles)):
        img = np.array(image.convert("L"))
        h, w = img.shape
        # 3. Rotate around the centre, filling the new corners with white
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        results.append(Image.fromarray(cv2.warpAffine(img, turn, (w, h), borderValue=255)))
        print(f"{i}: rotated {angle:+.2f} deg")
    return results


def straighten(images):
    """process_image cell 3. Estimate tilt with the Hough transform and rotate."""
    return rotate(images, estimate_tilt(images))

def straighten_rgb(images, angles=None):
    """Straighten colour images. The tilt is estimated once per image with
    estimate_tilt (on the thresholded image, as in process_image.ipynb), then
    each R, G and B channel is rotated by that angle with rotate and the
    channels are merged back together. Pass angles to reuse ones you already
    have. Returns RGB images."""
    if angles is None:
        angles = estimate_tilt(threshold(images))
    rotated = [rotate(get_channel(images, channel), angles) for channel in "RGB"]
    return [Image.merge("RGB", rgb) for rgb in zip(*rotated)]

def otsu_threshold(images):
    """process_image cell 6 (threshold step). Otsu threshold per image.
    For the notebook's Step 3, call:
        otsu_threshold(rotate(grayscale(originals), estimate_tilt(threshold(originals))))"""
    results = []
    for image in images:
        gray = np.array(image.convert("L"))
        t, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        print(f"Otsu {t:.0f}")
        results.append(Image.fromarray(otsu))
    return results


# =============================================================================
# Display
# =============================================================================

# some sort of plotting function
def histPlot(images, labels=None, graph_color="#2F3F7F", img_color="gray", title=None):
    n_img = len(images)
    fig, ax = plt.subplots(n_img, 2, figsize=(12, 4 * n_img), squeeze=False)

    for i in range(n_img):
        arr = np.asarray(images[i], dtype=np.float32)
        if arr.max() > 1:          # PIL / uint8 -> scale to 0 - 1
            arr /= 255.0

        ax[i][0].imshow(arr, cmap=img_color, vmin=0, vmax=1, interpolation="nearest")
        ax[i][0].axis("off")
        if labels:
            ax[i][0].set_title(labels[i])
        ax[i][1].hist(arr.ravel(), bins=64, range=(0, 1), color=graph_color)

    if title:  # CHANGED: new line
        fig.suptitle(title, fontsize=16)
    plt.tight_layout()


def show_images(images, img_ids=None, title=""):
    """color_correction cell 3. One row of images with titles (needs 2+ images)."""
    if img_ids is None:
        img_ids = [""] * len(images)
    # Plot
    fig, axes = plt.subplots(1, len(images), figsize=(6 * len(images), 6))

    for ax, img, img_id in zip(axes, images, img_ids):
        ax.imshow(img.convert("RGB"))
        ax.set_title(img_id)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def show_images_crop(images, img_ids=None, title=""):
    """Like show_images, but center-crops each image to a square (side = its
    shorter edge) so every panel has the same shape."""
    if img_ids is None:
        img_ids = [""] * len(images)
    squares = []
    for img in images:
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        squares.append(img.crop((left, top, left + side, top + side)))

    fig, axes = plt.subplots(1, len(squares), figsize=(6 * len(squares), 6), squeeze=False)

    for ax, img, img_id in zip(axes[0], squares, img_ids):
        ax.imshow(img.convert("RGB"))
        ax.set_title(img_id)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def show_images_fill(images, img_ids=None, title="", fill=(255, 255, 255)):
    """Like show_images, but pads each image to a square (side = its longer
    edge), centered, filling the empty space with `fill` (default white),
    so every panel has the same shape without cutting anything off."""
    if img_ids is None:
        img_ids = [""] * len(images)
    squares = []
    for img in images:
        img = img.convert("RGB")
        w, h = img.size
        side = max(w, h)
        square = Image.new("RGB", (side, side), fill)
        square.paste(img, ((side - w) // 2, (side - h) // 2))
        squares.append(square)

    fig, axes = plt.subplots(1, len(squares), figsize=(6 * len(squares), 6), squeeze=False)

    for ax, img, img_id in zip(axes[0], squares, img_ids):
        ax.imshow(img)
        ax.set_title(img_id)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def compare_horizontal(image_lists, titles, figsize=(18, 6)):
    """C3 cell 3 / A1 cell 7. image_lists = [originals, result1, result2, ...];
    draws one figure per image with the versions side by side."""
    for images in zip(*image_lists):
        fig, ax = plt.subplots(1, len(images), figsize=figsize)

        for a, image, title in zip(ax, images, titles):
          a.imshow(image)
          a.set_title(title)
          a.axis("off")

        plt.tight_layout()
        plt.show()


def compare_vertical(images_a, images_b, title_a="Original Grayscale",
                     title_b="Itensity Slicing 165-190 to 140", figsize=(14, 4)):
    """A2 cells 7-8 / process_image cell 6. Two grayscale versions stacked vertically."""
    for a_img, b_img in zip(images_a, images_b):
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        axes[0].imshow(a_img, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(title_a)
        axes[1].imshow(b_img, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title(title_b)

        for ax in axes:
          ax.axis("off")

        plt.tight_layout()
        plt.show()


def show_crop_region(images, box=(0.20, 0.58, 0.50, 0.82)):
    """C3 cell 1. Full image with the crop box outlined, next to the crop."""
    for img in images:
        w, h = img.size

        x1, y1 = int(w * box[0]), int(h * box[1])
        x2, y2 = int(w * box[2]), int(h * box[3])

        crop_c3 = img.crop((x1, y1, x2, y2))

        fig, ax = plt.subplots(1, 2, figsize=(15, 6))

        ax[0].imshow(img)
        ax[0].add_patch(Rectangle(
            (x1, y1), x2-x1, y2-y1,
            fill=False, edgecolor="red", linewidth=2
        ))
        ax[0].set_title("Original - Selected Region")
        ax[0].axis("off")

        ax[1].imshow(crop_c3)
        ax[1].set_title("C3 - Area of Focus")
        ax[1].axis("off")

        plt.tight_layout()
        plt.show()


def show_noise_inspection(images):
    """C3 cell 2. Grayscale, contrast-enhanced, and intensity histogram."""
    for crop_c3 in images:
        gray_c3 = ImageOps.grayscale(crop_c3)
        enhanced_c3 = ImageEnhance.Contrast(gray_c3).enhance(3)

        fig, ax = plt.subplots(1, 3, figsize=(16,5))

        ax[0].imshow(gray_c3, cmap="gray", vmin=0, vmax=255)
        ax[0].set_title("Original Grayscale")

        ax[1].imshow(enhanced_c3, cmap="gray", vmin=0, vmax=255)
        ax[1].set_title("Contrast Enhanced (For Inspection)")

        ax[2].hist(np.array(gray_c3).ravel(), bins=64, range=(0,255))
        ax[2].set_title("Pixel Intensity Histogram")
        ax[2].set_xlabel("Intensity (0-255)")
        ax[2].set_ylabel("Pixel Count")

        for a in ax[:2]:
          a.axis("off")

        plt.tight_layout()
        plt.show()


def plot_intensity_histogram(images):
    """A1 cell 3. 256-bin grayscale histogram."""
    for region in images:
        gray = np.array(region.convert("L"))

        plt.hist(gray.flatten(), bins=256, range=(0,256))
        plt.xlabel("Pixel intensity (0 = black, 255 = white)")
        plt.ylabel("Number of pixels")
        plt.title("Versailles paper intensity histogram")
        plt.show()


def show_dark_pixels(images):
    """A1 cell 4. Shows pixels below 210 (in black)."""
    for region in images:
        gray = np.array(region.convert("L"))
        dark_pixels = gray < 210
        plt.figure(figsize=(8,8))
        plt.imshow(~dark_pixels, cmap="gray", vmin=0, vmax=1)
        plt.title("Pixels with intensity below 210")
        plt.axis("off")
        plt.show()


def print_dark_percentage(images, threshold=210):
    """A1 cell 5."""
    for region in images:
        gray = np.array(region.convert("L"))
        selected = gray < threshold
        percentage = 100 * np.mean(selected)
        print(f"Pixels below {threshold}: {percentage: .2f}%")


def show_grayscale(images):
    """A2 cell 3."""
    for region in images:
        gray = np.array(region.convert("L"))

        plt.figure(figsize=(14,3))
        plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
        plt.title("A2 - Grayscale Wall Outline")
        plt.axis("off")
        plt.show()


def print_section_means(images):
    """A2 cell 4. Mean intensity of left / center / right 400 px columns."""
    for region in images:
        gray = np.array(region.convert("L"))
        left = gray[:,0:400]
        center = gray[:, 400:800]
        right = gray[:, 800:1200]

        print("Mean grayscale intensity:")
        print(f"Left: {left.mean():.2f}")
        print(f"Center: {center.mean():.2f}")
        print(f"Right: {right.mean():.2f}")


def plot_row_means(images):
    """A2 cell 5."""
    for region in images:
        gray = np.array(region.convert("L"))
        row_means = gray.mean(axis=1)

        plt.figure(figsize=(10,4))
        plt.plot(range(len(row_means)), row_means)

        plt.xlabel("Row within cropped image")
        plt.ylabel("Mean grayscale intensity (0-255)")
        plt.title("A2 - Grayscale Intensity by Row")
        plt.grid(True)
        plt.show()


def plot_line_profile(images):
    """A2 cell 6. Mean intensity of rows 7-13 along the x axis."""
    for region in images:
        gray = np.array(region.convert("L"))
        line_band = gray[7:13, :]
        line_profile = line_band.mean(axis=0)
        plt.figure(figsize=(14,4))
        plt.plot(line_profile, linewidth=1)
        plt.xlabel("Horizontal position within crop (pixels)")
        plt.ylabel("MEan grayscale intensity (0-255)")
        plt.title("A2 - Line Intensity Along Wall Outline")
        plt.grid(True)
        plt.show()


def show_guides(images_a, images_b, title_a="Thresholded", title_b="Straightened",
                names=None, angles=None):
    """process_image cell 4. Before/after with straight red guide lines."""
    # Compare before/after; the red guide lines are perfectly straight,
    # so tilted walls show up as drifting away from them
    if names is None:
        names = [str(i) for i in range(len(images_a))]
    for i, name in enumerate(names):
        title_b_i = f"{title_b} ({angles[i]:+.2f}°)" if angles is not None else title_b
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, im, title in ((axes[0], images_a[i], title_a),
                              (axes[1], images_b[i], title_b_i)):
            ax.imshow(im, cmap="gray")
            for frac in np.linspace(0.1, 0.9, 9):
                ax.axhline(frac * im.height, color="red", lw=0.5)
                ax.axvline(frac * im.width, color="red", lw=0.5)
            ax.set_title(f"{title}: {name}")
            ax.axis("off")
        plt.show()