"""Augmentation operations exactly as used by the Colab RL search.

`apply_augmentation` is copied verbatim from run_rl_colab_maximum.py (the
100-iteration GPU search). Its magnitudes are fractions in [0, 1] and its
operations behave differently from src/augmentations.py (for example Rotate
here spans -15 to +15 degrees), so a policy found by that search must be
replayed with these functions, not converted to src/augmentations levels.
"""
import random

from PIL import Image

SEARCH_OPS = [
    'AutoContrast', 'Brightness', 'Color', 'Contrast', 'Cutout',
    'Equalize', 'HorizontalFlip', 'Invert', 'Posterize', 'Rotate',
    'Sharpness', 'ShearX', 'ShearY', 'Solarize', 'TranslateX',
    'TranslateY', 'VerticalFlip'
]


def apply_augmentation(image, op_name, magnitude):
    """Apply single augmentation operation"""
    if op_name == 'AutoContrast':
        from PIL import ImageOps
        return ImageOps.autocontrast(image)
    
    elif op_name == 'Brightness':
        from PIL import ImageEnhance
        factor = 1.0 + magnitude * 0.9
        return ImageEnhance.Brightness(image).enhance(factor)
    
    elif op_name == 'Color':
        from PIL import ImageEnhance
        factor = 1.0 + magnitude * 0.9
        return ImageEnhance.Color(image).enhance(factor)
    
    elif op_name == 'Contrast':
        from PIL import ImageEnhance
        factor = 1.0 + magnitude * 0.9
        return ImageEnhance.Contrast(image).enhance(factor)
    
    elif op_name == 'Cutout':
        import numpy as np
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        cutout_size = int(min(h, w) * magnitude * 0.5)
        if cutout_size > 0:
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            x1 = max(0, x - cutout_size // 2)
            y1 = max(0, y - cutout_size // 2)
            x2 = min(w, x + cutout_size // 2)
            y2 = min(h, y + cutout_size // 2)
            img_array[y1:y2, x1:x2] = 128
        return Image.fromarray(img_array)
    
    elif op_name == 'Equalize':
        from PIL import ImageOps
        return ImageOps.equalize(image)
    
    elif op_name == 'HorizontalFlip':
        from PIL import ImageOps
        return ImageOps.mirror(image)
    
    elif op_name == 'Invert':
        from PIL import ImageOps
        return ImageOps.invert(image)
    
    elif op_name == 'Posterize':
        from PIL import ImageOps
        bits = int(8 - magnitude * 4)
        bits = max(1, bits)
        return ImageOps.posterize(image, bits)
    
    elif op_name == 'Rotate':
        angle = magnitude * 30 - 15
        return image.rotate(angle, fillcolor=(128, 128, 128))
    
    elif op_name == 'Sharpness':
        from PIL import ImageEnhance
        factor = 1.0 + magnitude * 0.9
        return ImageEnhance.Sharpness(image).enhance(factor)
    
    elif op_name == 'ShearX':
        shear = magnitude * 0.3 - 0.15
        return image.transform(image.size, Image.AFFINE, 
                             (1, shear, 0, 0, 1, 0), fillcolor=(128, 128, 128))
    
    elif op_name == 'ShearY':
        shear = magnitude * 0.3 - 0.15
        return image.transform(image.size, Image.AFFINE,
                             (1, 0, 0, shear, 1, 0), fillcolor=(128, 128, 128))
    
    elif op_name == 'Solarize':
        from PIL import ImageOps
        threshold = int(256 - magnitude * 256)
        return ImageOps.solarize(image, threshold)
    
    elif op_name == 'TranslateX':
        pixels = int(magnitude * image.size[0] * 0.3)
        return image.transform(image.size, Image.AFFINE,
                             (1, 0, pixels, 0, 1, 0), fillcolor=(128, 128, 128))
    
    elif op_name == 'TranslateY':
        pixels = int(magnitude * image.size[1] * 0.3)
        return image.transform(image.size, Image.AFFINE,
                             (1, 0, 0, 0, 1, pixels), fillcolor=(128, 128, 128))
    
    elif op_name == 'VerticalFlip':
        from PIL import ImageOps
        return ImageOps.flip(image)
    
    return image


class SearchPolicy:
    """Replays a 5x2 policy the way the Colab search's PolicyAugmentation did."""

    def __init__(self, sub_policies):
        if len(sub_policies) != 5:
            raise ValueError("Policy must have exactly 5 sub-policies.")
        checked = []
        for i, sub in enumerate(sub_policies, 1):
            if len(sub) != 2:
                raise ValueError(f"Sub-policy {i} must have exactly 2 operations.")
            ops = []
            for name, prob, mag in sub:
                if name not in SEARCH_OPS:
                    raise ValueError(f"Unknown search operation: {name}")
                prob, mag = float(prob), float(mag)
                if not (0.0 <= prob <= 1.0 and 0.0 <= mag <= 1.0):
                    raise ValueError(f"{name}: probability and magnitude must be in [0, 1].")
                ops.append((name, prob, mag))
            checked.append(ops)
        self.sub_policies = checked

    def __call__(self, image):
        sub_policy = random.choice(self.sub_policies)
        for op_name, prob, magnitude in sub_policy:
            if random.random() < prob:
                image = apply_augmentation(image, op_name, magnitude)
        return image
