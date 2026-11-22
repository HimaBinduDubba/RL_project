"""
Augmentation operations and Policy class for Indian Paintings.
All operations work on PIL Images before ToTensor.
"""

import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter


def _enhance_operation(img, enhancer_class, factor):
    """Helper for enhancement operations."""
    enhancer = enhancer_class(img)
    return enhancer.enhance(factor)


# ============================================================================
# GEOMETRIC TRANSFORMATIONS
# ============================================================================

def ShearX(img, magnitude, fill=128):
    """Shear image along X axis. Magnitude in range [-0.3, 0.3]."""
    if random.random() > 0.5:
        magnitude = -magnitude
    return img.transform(
        img.size, 
        Image.AFFINE, 
        (1, magnitude, 0, 0, 1, 0),
        fillcolor=fill
    )


def ShearY(img, magnitude, fill=128):
    """Shear image along Y axis. Magnitude in range [-0.3, 0.3]."""
    if random.random() > 0.5:
        magnitude = -magnitude
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0, 0, magnitude, 1, 0),
        fillcolor=fill
    )


def TranslateX(img, magnitude, fill=128):
    """Translate image along X axis. Magnitude is fraction of width."""
    pixels = int(magnitude * img.width)
    if random.random() > 0.5:
        pixels = -pixels
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0, pixels, 0, 1, 0),
        fillcolor=fill
    )


def TranslateY(img, magnitude, fill=128):
    """Translate image along Y axis. Magnitude is fraction of height."""
    pixels = int(magnitude * img.height)
    if random.random() > 0.5:
        pixels = -pixels
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0, 0, 0, 1, pixels),
        fillcolor=fill
    )


def Rotate(img, magnitude, fill=128):
    """Rotate image. Magnitude in degrees [-30, 30]."""
    if random.random() > 0.5:
        magnitude = -magnitude
    return img.rotate(magnitude, fillcolor=fill)


def HorizontalFlip(img, magnitude=None):
    """Flip image horizontally."""
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def Cutout(img, magnitude):
    """Apply cutout (random erasing). Magnitude is fraction of image size."""
    img = img.copy()
    w, h = img.size
    cutout_size = int(min(w, h) * magnitude)
    
    if cutout_size <= 0:
        return img
    
    # Random position
    x0 = random.randint(0, w - cutout_size)
    y0 = random.randint(0, h - cutout_size)
    
    # Draw gray rectangle
    pixels = img.load()
    for x in range(x0, min(x0 + cutout_size, w)):
        for y in range(y0, min(y0 + cutout_size, h)):
            pixels[x, y] = (128, 128, 128)
    
    return img


# ============================================================================
# COLOR TRANSFORMATIONS
# ============================================================================

def Brightness(img, magnitude):
    """Adjust brightness. Magnitude in range [0.1, 1.9]."""
    return _enhance_operation(img, ImageEnhance.Brightness, magnitude)


def Contrast(img, magnitude):
    """Adjust contrast. Magnitude in range [0.1, 1.9]."""
    return _enhance_operation(img, ImageEnhance.Contrast, magnitude)


def Color(img, magnitude):
    """Adjust color saturation. Magnitude in range [0.1, 1.9]."""
    return _enhance_operation(img, ImageEnhance.Color, magnitude)


def Sharpness(img, magnitude):
    """Adjust sharpness. Magnitude in range [0.1, 1.9]."""
    return _enhance_operation(img, ImageEnhance.Sharpness, magnitude)


def Posterize(img, magnitude):
    """Posterize image. Magnitude: number of bits [4, 8]."""
    bits = int(magnitude)
    return ImageOps.posterize(img, bits)


def Solarize(img, magnitude):
    """Solarize image. Magnitude: threshold [0, 256]."""
    threshold = int(magnitude)
    return ImageOps.solarize(img, threshold)


def AutoContrast(img, magnitude=None):
    """Apply autocontrast."""
    return ImageOps.autocontrast(img)


def Equalize(img, magnitude=None):
    """Apply histogram equalization."""
    return ImageOps.equalize(img)


def Invert(img, magnitude=None):
    """Invert colors."""
    return ImageOps.invert(img)


def Identity(img, magnitude=None):
    """Identity operation (no change)."""
    return img


# ============================================================================
# OPERATION MAPPING
# ============================================================================

# Map operation names to functions
OPERATIONS = {
    'ShearX': ShearX,
    'ShearY': ShearY,
    'TranslateX': TranslateX,
    'TranslateY': TranslateY,
    'Rotate': Rotate,
    'HorizontalFlip': HorizontalFlip,
    'Cutout': Cutout,
    'Brightness': Brightness,
    'Contrast': Contrast,
    'Color': Color,
    'Sharpness': Sharpness,
    'Posterize': Posterize,
    'Solarize': Solarize,
    'AutoContrast': AutoContrast,
    'Equalize': Equalize,
    'Invert': Invert,
    'Identity': Identity,
}


def get_magnitude_range(op_name):
    """Get the magnitude range for an operation.
    
    Returns (min, max) tuple. Magnitude level 0-9 will be mapped to this range.
    """
    ranges = {
        'ShearX': (0.0, 0.3),
        'ShearY': (0.0, 0.3),
        'TranslateX': (0.0, 0.3),
        'TranslateY': (0.0, 0.3),
        'Rotate': (0, 30),
        'Cutout': (0.0, 0.3),
        'Brightness': (0.1, 1.9),
        'Contrast': (0.1, 1.9),
        'Color': (0.1, 1.9),
        'Sharpness': (0.1, 1.9),
        'Posterize': (4, 8),
        'Solarize': (0, 256),
        'HorizontalFlip': (0, 1),
        'AutoContrast': (0, 1),
        'Equalize': (0, 1),
        'Invert': (0, 1),
        'Identity': (0, 1),
    }
    return ranges.get(op_name, (0, 1))


def magnitude_to_value(op_name, magnitude_level):
    """Convert magnitude level (0-9) to actual magnitude value.
    
    Args:
        op_name: Name of the operation
        magnitude_level: Integer from 0 to 9
        
    Returns:
        Actual magnitude value for the operation
    """
    min_val, max_val = get_magnitude_range(op_name)
    
    # Linear interpolation
    magnitude = min_val + (max_val - min_val) * (magnitude_level / 9.0)
    
    # Special handling for discrete operations
    if op_name == 'Posterize':
        magnitude = int(magnitude)
    elif op_name == 'Solarize':
        magnitude = int(magnitude)
    
    return magnitude


def apply_operation(img, op_name, probability, magnitude_level, fill=128):
    """Apply an augmentation operation with given probability.
    
    Args:
        img: PIL Image
        op_name: Name of the operation
        probability: Probability of applying (0.0 to 1.0)
        magnitude_level: Magnitude level (0 to 9)
        fill: Fill color for geometric operations
        
    Returns:
        Augmented PIL Image
    """
    if random.random() > probability:
        return img
    
    if op_name not in OPERATIONS:
        return img
    
    op_func = OPERATIONS[op_name]
    magnitude = magnitude_to_value(op_name, magnitude_level)
    
    # Operations that don't use magnitude
    if op_name in ['HorizontalFlip', 'AutoContrast', 'Equalize', 'Invert', 'Identity']:
        return op_func(img)
    
    # Geometric operations use fill color
    elif op_name in ['ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']:
        return op_func(img, magnitude, fill=fill)
    
    # Other operations
    else:
        return op_func(img, magnitude)


# ============================================================================
# POLICY CLASS
# ============================================================================

class Policy:
    """Augmentation policy consisting of sub-policies.
    
    A policy has 5 sub-policies. Each sub-policy has 2 operations.
    Each operation has (name, probability, magnitude_level).
    
    On each image, one sub-policy is chosen uniformly at random,
    then both operations are applied sequentially with their probabilities.
    """
    
    def __init__(self, sub_policies):
        """Initialize policy.
        
        Args:
            sub_policies: List of 5 sub-policies. Each sub-policy is a list of 2 tuples:
                         [(op_name, probability, magnitude_level), ...]
        """
        assert len(sub_policies) == 5, "Policy must have exactly 5 sub-policies"
        for sp in sub_policies:
            assert len(sp) == 2, "Each sub-policy must have exactly 2 operations"
            for op in sp:
                assert len(op) == 3, "Each operation must be (name, prob, mag_level)"
                op_name, prob, mag = op
                assert op_name in OPERATIONS, f"Unknown operation: {op_name}"
                assert 0.0 <= prob <= 1.0, f"Probability must be in [0, 1]: {prob}"
                assert 0 <= mag <= 9, f"Magnitude level must be in [0, 9]: {mag}"
        
        self.sub_policies = sub_policies
    
    def __call__(self, img, fill=128):
        """Apply policy to image.
        
        Args:
            img: PIL Image
            fill: Fill color for geometric operations
            
        Returns:
            Augmented PIL Image
        """
        # Choose one sub-policy uniformly at random
        sub_policy = random.choice(self.sub_policies)
        
        # Apply both operations in sequence
        for op_name, probability, magnitude_level in sub_policy:
            img = apply_operation(img, op_name, probability, magnitude_level, fill)
        
        return img
    
    def to_dict(self):
        """Convert policy to dictionary for JSON serialization."""
        return {
            'sub_policies': [
                [
                    {'op': op_name, 'prob': float(prob), 'mag': int(mag)}
                    for op_name, prob, mag in sub_policy
                ]
                for sub_policy in self.sub_policies
            ]
        }
    
    @classmethod
    def from_dict(cls, policy_dict):
        """Create policy from dictionary."""
        sub_policies = [
            [
                (op['op'], op['prob'], op['mag'])
                for op in sub_policy
            ]
            for sub_policy in policy_dict['sub_policies']
        ]
        return cls(sub_policies)
    
    def __repr__(self):
        """String representation."""
        lines = ["Policy("]
        for i, sub_policy in enumerate(self.sub_policies):
            lines.append(f"  Sub-policy {i+1}:")
            for op_name, prob, mag in sub_policy:
                lines.append(f"    {op_name}(prob={prob:.2f}, mag={mag})")
        lines.append(")")
        return '\n'.join(lines)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_all_operations():
    """Get list of all operation names."""
    return list(OPERATIONS.keys())


def create_random_policy():
    """Create a random policy for testing."""
    all_ops = get_all_operations()
    
    sub_policies = []
    for _ in range(5):
        sub_policy = []
        for _ in range(2):
            op_name = random.choice(all_ops)
            prob = random.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            mag = random.randint(0, 9)
            sub_policy.append((op_name, prob, mag))
        sub_policies.append(sub_policy)
    
    return Policy(sub_policies)


def create_identity_policy():
    """Create a policy that does nothing (for baseline)."""
    sub_policies = [
        [('Identity', 1.0, 0), ('Identity', 1.0, 0)]
        for _ in range(5)
    ]
    return Policy(sub_policies)


def apply_policy_to_dataset(dataset, policy, apply_base_transforms=True):
    """Apply a policy to a dataset.
    
    Args:
        dataset: Dataset to augment
        policy: Policy to apply
        apply_base_transforms: Whether to keep base transforms
        
    Returns:
        New dataset with policy applied
    """
    # For now, return the dataset as-is since we can't easily modify transforms
    # In practice, this would create a new dataset with the policy in the transform
    return dataset


if __name__ == '__main__':
    # Test operations
    print("Available operations:")
    for op_name in get_all_operations():
        min_val, max_val = get_magnitude_range(op_name)
        print(f"  {op_name:20s} magnitude range: [{min_val}, {max_val}]")
    
    print("\nTesting random policy creation...")
    policy = create_random_policy()
    print(policy)
    
    print("\nTesting policy serialization...")
    policy_dict = policy.to_dict()
    print(f"Serialized to dict with {len(policy_dict['sub_policies'])} sub-policies")
    
    reconstructed = Policy.from_dict(policy_dict)
    print("Successfully reconstructed from dict")
    
    print("\nTesting on dummy image...")
    dummy_img = Image.new('RGB', (224, 224), color='red')
    augmented = policy(dummy_img)
    print(f"Input size: {dummy_img.size}, Output size: {augmented.size}")
    print("✓ All tests passed!")
