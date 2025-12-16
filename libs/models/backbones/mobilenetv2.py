
import torch.nn as nn
from mmdet.registry import MODELS
from torchvision.models import mobilenet_v2

@MODELS.register_module()
class MobileNetV2(nn.Module):
    def __init__(self, pretrained=True, out_indices=(3, 6, 13, 18)):
        super(MobileNetV2, self).__init__()
        self.out_indices = out_indices
        self.mobilenet = mobilenet_v2(pretrained=pretrained)
        
        # The original mobilenet is designed for classification, 
        # so we only need the feature extraction part.
        self.features = self.mobilenet.features

    def forward(self, x):
        outputs = []
        for i, module in enumerate(self.features):
            x = module(x)
            if i in self.out_indices:
                outputs.append(x)
        return outputs
