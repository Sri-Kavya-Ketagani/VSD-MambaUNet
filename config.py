import torch

class Config:
    # Training
    NUM_EPOCHS = 300
    NUM_FOLDS = 5
    INIT_LR = 0.01
    MOMENTUM = 0.99
    WEIGHT_DECAY = 3e-5
    POLY_POWER = 0.9  # for polynomial LR decay
    USE_AMP = True  # Enable/Disable AMP
    AMP_DTYPE = torch.float16  # or torch.bfloat16 if supported
    AMP_VALIDATION = False

    # Model
    IN_CHANNELS = 1
    NUM_CLASSES = 4
    BASE_DIM = 32
    
    # Data
    IMG_SIZE = (14, 256, 256)  # D, H, W
    
    # Paths
    CHECKPOINT_DIR = "./checkpoints"
    RESULT_DIR = "./results"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = Config()