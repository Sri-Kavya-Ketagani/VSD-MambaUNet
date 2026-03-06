from sklearn.model_selection import KFold
import os
import os
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd, 
    ScaleIntensityRanged, RandRotated, RandFlipd, 
    RandZoomd, RandAffined, EnsureTyped, Orientationd,
    SpatialPadd, Resized
)
from typing import List, Tuple, Optional

class ACDCDataset3D(Dataset):
    def __init__(self, 
                 root_dir: str,
                 patient_ids: Optional[List[str]] = None,
                 phase: str = 'train',
                 target_spacing: Tuple[float, float, float] = (6.35, 1.52, 1.52),
                 crop_size: Tuple[int, int, int] = (16, 256, 224),
                 augment: bool = True):
        
        self.root_dir = root_dir
        self.phase = phase
        self.target_spacing = target_spacing
        self.crop_size = crop_size
        self.augment = augment and phase == 'train'
        
        # Get patient directories
        self.patient_dirs = sorted([
            d for d in os.listdir(root_dir) 
            if d.startswith('patient') and os.path.isdir(os.path.join(root_dir, d))
        ]) if patient_ids is None else sorted(patient_ids)
            
        # Collect samples
        self.samples = self._collect_samples()
        self.transforms = self._build_transforms()

    def _collect_samples(self) -> List[Tuple[str, str]]:
        samples = []
        for patient in self.patient_dirs:
            patient_path = os.path.join(self.root_dir, patient)
            
            # Find all frame files (excluding the 4d file)
            frame_files = [
                f for f in os.listdir(patient_path) 
                if f.endswith('.nii') 
                and '_gt' not in f 
                and not f.endswith('_4d.nii')
            ]
            
            for frame_file in sorted(frame_files):
                frame_num = frame_file.split('frame')[-1].split('.nii')[0]
                gt_file = frame_file.replace('.nii', '_gt.nii')
                
                if os.path.exists(os.path.join(patient_path, gt_file)):
                    samples.append((patient, frame_num))
        
        if not samples:
            raise ValueError(f"No valid samples found in {self.root_dir}")
        return samples

    def _build_transforms(self):
        transforms = [
            LoadImaged(keys=['image', 'mask'], reader='NibabelReader'),
            EnsureChannelFirstd(keys=['image', 'mask']),
            Orientationd(keys=['image', 'mask'], axcodes='LPS'),
            Spacingd(keys=['image', 'mask'], pixdim=self.target_spacing, mode=('bilinear', 'nearest')),
            ScaleIntensityRanged(keys=['image'], a_min=-1000, a_max=1000, b_min=0, b_max=1, clip=True),
            SpatialPadd(keys=['image', 'mask'], spatial_size=self.crop_size),
            Resized(keys=['image', 'mask'], spatial_size=self.crop_size, mode=('trilinear', 'nearest')),
            EnsureTyped(keys=['image', 'mask'])
        ]
        
        if self.augment:
            transforms.extend([
                RandRotated(keys=['image', 'mask'], range_x=15, prob=0.5, mode=('bilinear', 'nearest')),
                RandFlipd(keys=['image', 'mask'], spatial_axis=[0,1,2], prob=0.5),
                RandZoomd(keys=['image', 'mask'], min_zoom=0.9, max_zoom=1.1, prob=0.5, mode=('trilinear', 'nearest')),
                RandAffined(keys=['image', 'mask'], mode=('bilinear', 'nearest'), prob=0.5,
                           rotate_range=(0.15,0.15,0.15), scale_range=(0.1,0.1,0.1), translate_range=(10,10,10))
            ])
        
        return Compose(transforms)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        patient, frame = self.samples[idx]
        data = {
            'image': os.path.join(self.root_dir, patient, f"{patient}_frame{frame}.nii"),
            'mask': os.path.join(self.root_dir, patient, f"{patient}_frame{frame}_gt.nii")
        }
        
        data = self.transforms(data)
        image = data['image'].float()  # (C, D, H, W)
        mask = data['mask'].long()  # (D, H, W)

        # DEBUG: Check label values
        unique_vals = torch.unique(mask)
        #print(f"Sample {idx}: Unique mask values: {unique_vals}")
    
        # Ensure labels are in valid range [0, 3]
        assert torch.all(mask >= 0) and torch.all(mask <= 3), \
            f"Invalid label values: min={mask.min()}, max={mask.max()}"


        return image, mask


class ACDCDataModule:
    def __init__(self, 
                 data_dir: str,
                 batch_size: int = 4,
                 num_workers: int = 0,
                 test_ratio: float = 0.2,  # Fixed test set (20%)
                 n_folds: int = 5,        # 5-fold CV on train+val
                 random_seed: int = 42):
        
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.test_ratio = test_ratio
        self.n_folds = n_folds
        self.random_seed = random_seed
        
        # Collect all patient IDs
        self.all_patients = sorted([
            d for d in os.listdir(data_dir) 
            if d.startswith('patient') and os.path.isdir(os.path.join(data_dir, d))
        ])
        
        # Fixed split: test set (20%) is held out
        self.train_val_patients, self.test_patients = train_test_split(
            self.all_patients,
            test_size=self.test_ratio,
            random_state=self.random_seed
        )
        
        # Initialize KFold for cross-validation on train_val_patients
        self.kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        self.current_fold = 0
        self._setup_fold(0)  # Start with fold 0
    
    def _setup_fold(self, fold_idx):
        """Setup train and val patients for a specific fold"""
        self.current_fold = fold_idx
        # Convert KFold split into train/val indices
        train_indices, val_indices = list(self.kfold.split(self.train_val_patients))[fold_idx]
        
        # Get patient IDs for this fold
        self.train_patients = [self.train_val_patients[i] for i in train_indices]
        self.val_patients = [self.train_val_patients[i] for i in val_indices]
    
    def set_fold(self, fold_idx):
        """Switch to a different fold (0 to n_folds-1)"""
        if fold_idx >= self.n_folds:
            raise ValueError(f"Fold index must be < {self.n_folds}")
        self._setup_fold(fold_idx)
    
    def get_datasets(self):
        """Get datasets for the current fold"""
        train_ds = ACDCDataset3D(
            root_dir=self.data_dir,
            patient_ids=self.train_patients,
            phase='train',
            augment=True
        )
        
        val_ds = ACDCDataset3D(
            root_dir=self.data_dir,
            patient_ids=self.val_patients,
            phase='val',
            augment=False
        )
        
        test_ds = ACDCDataset3D(
            root_dir=self.data_dir,
            patient_ids=self.test_patients,
            phase='test',
            augment=False
        )
        
        return train_ds, val_ds, test_ds
    
    def get_loaders(self):
        """Get data loaders for the current fold"""
        train_ds, val_ds, test_ds = self.get_datasets()
        
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )
        
        test_loader = DataLoader(
            test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers
        )
        
        return train_loader, val_loader, test_loader