"""
Search space definitions for augmentation policy search.
Defines both full and art-safe search spaces.
"""

# Full search space - includes all operations
FULL_SEARCH_SPACE = [
    'ShearX',
    'ShearY',
    'TranslateX',
    'TranslateY',
    'Rotate',
    'HorizontalFlip',
    'Cutout',
    'Brightness',
    'Contrast',
    'Color',
    'Sharpness',
    'Posterize',
    'Solarize',
    'AutoContrast',
    'Equalize',
    'Invert',
    'Identity',
]

# Art-safe search space - excludes color-destroying operations
# These operations can change the fundamental color palette that defines painting styles
ART_SAFE_SEARCH_SPACE = [
    'ShearX',
    'ShearY',
    'TranslateX',
    'TranslateY',
    'Rotate',
    'HorizontalFlip',
    'Cutout',
    'Brightness',
    'Contrast',
    # 'Color',       # Removed - can destroy saturation-based style cues
    'Sharpness',
    # 'Posterize',   # Removed - reduces color depth, destroys subtle color variations
    # 'Solarize',    # Removed - inverts colors above threshold, destroys palette
    'AutoContrast',
    'Equalize',
    # 'Invert',      # Removed - completely inverts all colors
    'Identity',
]

# Probability discretization (11 values)
PROBABILITY_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Magnitude discretization (10 levels)
MAGNITUDE_LEVELS = list(range(10))  # 0, 1, 2, ..., 9

# Color-sensitive operations (for analysis)
COLOR_DESTROYING_OPS = ['Color', 'Posterize', 'Solarize', 'Invert']
COLOR_MILD_OPS = ['Brightness', 'Contrast', 'AutoContrast', 'Equalize']
COLOR_SAFE_OPS = [op for op in FULL_SEARCH_SPACE if op not in COLOR_DESTROYING_OPS + COLOR_MILD_OPS]


def get_search_space(space_type='full'):
    """Get the search space.
    
    Args:
        space_type: 'full' or 'art_safe'
        
    Returns:
        List of operation names
    """
    if space_type == 'full':
        return FULL_SEARCH_SPACE.copy()
    elif space_type == 'art_safe':
        return ART_SAFE_SEARCH_SPACE.copy()
    else:
        raise ValueError(f"Unknown space type: {space_type}")


def get_num_operations(space_type='full'):
    """Get number of operations in search space."""
    return len(get_search_space(space_type))


def get_num_probabilities():
    """Get number of probability values."""
    return len(PROBABILITY_VALUES)


def get_num_magnitudes():
    """Get number of magnitude levels."""
    return len(MAGNITUDE_LEVELS)


def get_search_space_size(space_type='full'):
    """Calculate total search space size.
    
    For a policy with 5 sub-policies, 2 operations per sub-policy:
    Size = (num_ops * num_probs * num_mags)^(5*2)
    
    This is the number of possible policies.
    """
    num_ops = get_num_operations(space_type)
    num_probs = get_num_probabilities()
    num_mags = get_num_magnitudes()
    
    choices_per_op = num_ops * num_probs * num_mags
    total_ops_per_policy = 5 * 2  # 5 sub-policies, 2 ops each
    
    return choices_per_op ** total_ops_per_policy


def is_color_destroying(op_name):
    """Check if operation destroys color information."""
    return op_name in COLOR_DESTROYING_OPS


def is_color_mild(op_name):
    """Check if operation mildly affects color."""
    return op_name in COLOR_MILD_OPS


def is_color_safe(op_name):
    """Check if operation is color-safe."""
    return op_name in COLOR_SAFE_OPS


def categorize_operations():
    """Categorize all operations by color sensitivity."""
    return {
        'color_destroying': COLOR_DESTROYING_OPS,
        'color_mild': COLOR_MILD_OPS,
        'color_safe': COLOR_SAFE_OPS
    }


if __name__ == '__main__':
    print("=" * 80)
    print("SEARCH SPACE DEFINITIONS")
    print("=" * 80)
    
    print(f"\n📊 Full Search Space: {get_num_operations('full')} operations")
    for op in get_search_space('full'):
        if is_color_destroying(op):
            flag = "🔴 COLOR-DESTROYING"
        elif is_color_mild(op):
            flag = "🟡 COLOR-MILD"
        else:
            flag = "🟢 COLOR-SAFE"
        print(f"  {op:20s} {flag}")
    
    print(f"\n🎨 Art-Safe Search Space: {get_num_operations('art_safe')} operations")
    for op in get_search_space('art_safe'):
        if is_color_mild(op):
            flag = "🟡 COLOR-MILD"
        else:
            flag = "🟢 COLOR-SAFE"
        print(f"  {op:20s} {flag}")
    
    print(f"\n📈 Discretization:")
    print(f"  Probabilities: {get_num_probabilities()} values {PROBABILITY_VALUES}")
    print(f"  Magnitudes:    {get_num_magnitudes()} levels {MAGNITUDE_LEVELS}")
    
    print(f"\n🔢 Search Space Size:")
    full_size = get_search_space_size('full')
    safe_size = get_search_space_size('art_safe')
    
    print(f"  Full:     {full_size:.2e} possible policies")
    print(f"  Art-Safe: {safe_size:.2e} possible policies")
    
    print(f"\n📋 Operations Removed in Art-Safe Space:")
    removed = set(get_search_space('full')) - set(get_search_space('art_safe'))
    for op in removed:
        print(f"  ❌ {op}")
    
    print(f"\n✅ Choices per operation: {get_num_operations('full')} ops × "
          f"{get_num_probabilities()} probs × {get_num_magnitudes()} mags = "
          f"{get_num_operations('full') * get_num_probabilities() * get_num_magnitudes()} choices")
    
    print(f"\n🎯 Why this matters:")
    print("  - Full space lets RL learn which color ops to avoid")
    print("  - Art-safe space prevents learning color-destroying policies")
    print("  - Ablation will compare: Does RL learn to avoid bad ops?")
