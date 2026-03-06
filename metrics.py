import numpy as np
import torch
import torch.nn.functional as F

def compute_3d_metrics(outputs, targets, num_classes=4):
    """
    Compute per-class Dice and HD95 for 3D volumes
    """
    # Convert to numpy for medpy compatibility
    preds = torch.argmax(outputs, dim=1).cpu().numpy()  # [B, D, H, W]
    targets = targets.squeeze(1).cpu().numpy()  # [B, D, H, W]
    
    batch_dice = []
    batch_hd95 = []
    
    for i in range(len(preds)):
        dice_scores = []
        hd95_scores = []
        
        for class_idx in range(num_classes):
            # Dice
            dice = compute_dice(targets[i], preds[i], class_idx)
            dice_scores.append(dice)
            
            # HD95 (only if both exist)
            if np.any(targets[i] == class_idx) and np.any(preds[i] == class_idx):
                hd95_val = compute_hd95(targets[i], preds[i], class_idx)
            else:
                hd95_val = np.nan
            hd95_scores.append(hd95_val)
        
        batch_dice.append(dice_scores)
        batch_hd95.append(hd95_scores)
    
    return np.array(batch_dice), np.array(batch_hd95)

# Your existing 2D functions work for 3D too!
def compute_dice(y_true, y_pred, class_idx):
    y_true_c = (y_true == class_idx).astype(np.float32)
    y_pred_c = (y_pred == class_idx).astype(np.float32)

    intersection = np.sum(y_true_c * y_pred_c)
    union = np.sum(y_true_c) + np.sum(y_pred_c)
    return 2 * intersection / (union + 1e-6)

def compute_hd95(y_true, y_pred, class_idx):
    from medpy.metric.binary import hd95
    y_true_c = (y_true == class_idx).astype(np.uint8)
    y_pred_c = (y_pred == class_idx).astype(np.uint8)

    if np.any(y_true_c) and np.any(y_pred_c):
        return hd95(y_true_c, y_pred_c)
    return np.nan