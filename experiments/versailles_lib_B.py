
import numpy as np
from PIL import Image
from skimage import color, filters, morphology
from scipy.ndimage import median_filter

def adaptive_color_restoration(images):
  """C4-C6 Adaptive thresholding, morphology and color recombination"""

  results = []

  for img in images:

    #C4 Adaptive Thresholding
    rgb = np.array(img.convert("RGB")) / 255.0
    gray = color.rgb2gray(rgb)

    smoothed = median_filter(gray, size=3)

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
