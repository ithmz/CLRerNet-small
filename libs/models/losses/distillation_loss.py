import torch
import torch.nn as nn
from mmdet.registry import MODELS

@MODELS.register_module()
class DistillationLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(DistillationLoss, self).__init__()
        self.loss_weight = loss_weight
        self.loss = nn.MSELoss()

    def forward(self, student_preds, teacher_preds):
        return self.loss(student_preds, teacher_preds) * self.loss_weight
