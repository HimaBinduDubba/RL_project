"""
Child models for augmentation policy evaluation.
- Proxy CNN: Fast 4-block CNN for RL search
- ResNet-18: For final evaluation (scratch & pretrained)
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ProxyCNN(nn.Module):
    """Fast proxy model for RL search.
    
    4 conv blocks: Conv-BN-ReLU-MaxPool
    Widths: 32, 64, 128, 256
    Global average pooling + linear head
    """
    
    def __init__(self, num_classes=14, input_channels=3):
        super(ProxyCNN, self).__init__()
        
        # Conv blocks
        self.conv1 = self._make_conv_block(input_channels, 32)
        self.conv2 = self._make_conv_block(32, 64)
        self.conv3 = self._make_conv_block(64, 128)
        self.conv4 = self._make_conv_block(128, 256)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.fc = nn.Linear(256, num_classes)
        
    def _make_conv_block(self, in_channels, out_channels):
        """Create a conv-bn-relu-pool block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def forward(self, x):
        """Forward pass."""
        x = self.conv1(x)  # H/2, W/2
        x = self.conv2(x)  # H/4, W/4
        x = self.conv3(x)  # H/8, W/8
        x = self.conv4(x)  # H/16, W/16
        
        x = self.gap(x)    # 1x1
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x


class ResNet18Classifier(nn.Module):
    """ResNet-18 classifier.
    
    Can be initialized from scratch or with ImageNet pretrained weights.
    """
    
    def __init__(self, num_classes=14, pretrained=False):
        super(ResNet18Classifier, self).__init__()
        
        # Load ResNet-18
        if pretrained:
            self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.resnet = models.resnet18(weights=None)
        
        # Replace final FC layer
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)
        
        self.pretrained = pretrained
    
    def forward(self, x):
        """Forward pass."""
        return self.resnet(x)


def get_model(model_type='proxy', num_classes=14, pretrained=False):
    """Factory function to get a model.
    
    Args:
        model_type: 'proxy', 'resnet18'
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights (only for ResNet)
        
    Returns:
        Model instance
    """
    if model_type == 'proxy':
        return ProxyCNN(num_classes=num_classes)
    elif model_type == 'resnet18':
        return ResNet18Classifier(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("=" * 80)
    print("TESTING CHILD MODELS")
    print("=" * 80)
    
    # Test ProxyCNN
    print("\n[1/3] Testing ProxyCNN...")
    proxy = ProxyCNN(num_classes=14)
    dummy_input = torch.randn(2, 3, 96, 96)
    output = proxy(dummy_input)
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {count_parameters(proxy):,}")
    print("  [OK] ProxyCNN works")
    
    # Test ResNet-18 (scratch)
    print("\n[2/3] Testing ResNet-18 (scratch)...")
    resnet_scratch = ResNet18Classifier(num_classes=14, pretrained=False)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = resnet_scratch(dummy_input)
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {count_parameters(resnet_scratch):,}")
    print("  [OK] ResNet-18 (scratch) works")
    
    # Test ResNet-18 (pretrained)
    print("\n[3/3] Testing ResNet-18 (pretrained)...")
    try:
        resnet_pretrained = ResNet18Classifier(num_classes=14, pretrained=True)
        output = resnet_pretrained(dummy_input)
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Parameters: {count_parameters(resnet_pretrained):,}")
        print("  [OK] ResNet-18 (pretrained) works")
    except Exception as e:
        print(f"  [WARN] Could not load pretrained weights: {e}")
        print("  This is OK - will download when needed")
    
    print("\n[OK] All model tests passed!")
