"""CNN that predicts attributes (the concept layer). There is no class head:
the animal is obtained afterwards by matching against the table."""
import timm
import torch.nn as nn

from .data import LEGS_VALUES


class AttributeNet(nn.Module):
    def __init__(self, backbone, n_attributes, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.attr_head = nn.Linear(d, n_attributes)
        self.legs_head = nn.Linear(d, len(LEGS_VALUES))

    def forward(self, x):
        f = self.backbone(x)
        return self.attr_head(f), self.legs_head(f)

    def param_groups(self, lr_backbone, lr_head):
        return [
            {"params": self.backbone.parameters(), "lr": lr_backbone},
            {"params": list(self.attr_head.parameters()) + list(self.legs_head.parameters()),
             "lr": lr_head},
        ]
