# VSD-MambaUNet: Variance-guided Selective Directional Mamba UNet for 3D Medical Image Segmentation

This repository contains the official implementation of **VSD-MambaUNet**, a hybrid CNN–Mamba model designed for accurate and efficient **3D medical image segmentation**. VSD-MambaUNet integrates a Variance-guided Selective Directional (VSD) Mamba module into a U-Net style architecture to capture both local features and long-range inter-slice dependencies, with selective refinement on high-variance regions.  

## Datasets

VSD-MambaUNet is evaluated on four publicly avialable 3D benchmark datasets including, ACDC, Synapse, LCTSC and Brats-Africa 2024.

Before running the training or testing scripts, ensure that the datasets (ACDC, Synapse, LCTSC) are downloaded and organized in the following structure (you can adjust this in the code if needed):
```
datasets/
├── ACDC/
│ ├── images/
│ └── labels/
├── Synapse/
│ ├── images/
│ └── labels/
├── LCTSC/
│ ├── images/
│ └── labels/
├── Brats2024/
│ ├── images/
│ └── labels/


</details>
```

## Environment Setup

- **Python:** 3.10+  
- **PyTorch:** 2.5+  
- Other dependencies: see `requirements.txt`

Install all required packages:

```bash
pip install -r requirements.txt


## Train/Test Instructions
Before training, please configure the dataset path in train.py. You can adjust other parameters such as batch_size, epochs, etc., as needed.

Run the training script:

```bash
python train.py
```

Similarly for testing, configure the test dataset and output_dir paths to save model predictions and then run:

```bash
python test.py
```


## Codes used in our experiments and Acknowledgements
[Attention U-Net](https://github.com/bigmb/Unet-Segmentation-Pytorch-Nest-of-Unets)

[UNet++](https://github.com/qubvel-org/segmentation_models.pytorch) 

[TransUNet](https://github.com/Beckschen/TransUNet)

[Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet)

## References
[1] O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved ?" in IEEE Transactions on Medical Imaging, vol. 37, no. 11, pp. 2514-2525, Nov. 2018
doi: 10.1109/TMI.2018.2837502

[2] inzhong Yang, Greg Sharp, Harini Veeraraghavan, Wouter Van Elmpt, Andre Dekker, T Lustberg, and M Gooding. Data from lung ct segmentation challenge 2017 (lctsc). The Cancer Imaging Archive, 2017

[3] Chen, J., Lu, Y., Yu, Q., Luo, X., Adeli, E., Wang, Y., ... & Zhou, Y. (2021). Transunet: Transformers make strong encoders for medical image segmentation. arXiv preprint arXiv:2102.04306.
