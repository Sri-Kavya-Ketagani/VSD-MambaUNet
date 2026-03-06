import torch
import torch.nn as nn
import torch.nn.functional as F

class Combined3DLoss(nn.Module):
    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super(Combined3DLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
    
    def forward(self, outputs, labels):
        # Compute Cross-Entropy Loss
        # Handle different label formats
        if labels.dim() == 5 and labels.shape[1] == 1:
            labels = labels.squeeze(1)  # [B,1,D,H,W] -> [B,D,H,W]
    
        # CrossEntropy expects: outputs [B,C,D,H,W], labels [B,D,H,W]
        ce_loss = F.cross_entropy(outputs, labels.long())

        # Compute Dice Loss
        dice_loss = self.dice_loss(outputs, labels)

        # Combine both losses
        total_loss = (self.ce_weight * ce_loss) + (self.dice_weight * dice_loss)
        return total_loss
    
    def dice_loss(self, outputs, labels, smooth=1e-6):
        num_classes = outputs.size(1)
        device = outputs.device

        # Handle different label formats
        if labels.dim() == 5 and labels.shape[1] == 1:
            labels = labels.squeeze(1)  # [B,1,D,H,W] -> [B,D,H,W]

        # One-hot encode labels to shape [B, C, D, H, W]
        labels_one_hot = F.one_hot(labels.long(), num_classes).permute(0, 4, 1, 2, 3).float().to(device)

        # Convert outputs to probabilities (softmax)
        probs = F.softmax(outputs, dim=1)

        # Flatten for Dice computation
        probs = probs.contiguous().view(outputs.size(0), num_classes, -1)
        labels_one_hot = labels_one_hot.contiguous().view(outputs.size(0), num_classes, -1)

        # Compute intersection and union
        intersection = (probs * labels_one_hot).sum(dim=2)
        union = probs.sum(dim=2) + labels_one_hot.sum(dim=2)

        # Compute Dice score
        dice_score = (2.0 * intersection + smooth) / (union + smooth)

        # Dice Loss is 1 - mean Dice score across all classes
        dice_loss = 1 - dice_score.mean()
        return dice_loss