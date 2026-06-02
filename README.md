# End-to-End Digit Detection and Recognition Pipeline

Developed a computer vision pipeline for detecting and recognizing digit sequences in natural images. The project combines region proposal, CNN-based classification, and post-processing to localize digits in unconstrained scene imagery using the SVHN dataset as the primary supervised training source.

## Overview

This repository packages a class project as a standalone computer vision project. The codebase covers dataset preparation, model training, multi-scale digit proposal generation, classification, and end-to-end inference. The public repository excludes heavy datasets, checkpoints, and generated outputs, but keeps the code and documentation needed to understand and reproduce the work locally.

## Features

- CNN-based digit classification
- WideResNet implementation
- Transfer learning with VGG16
- MSER region proposal generation
- Multi-scale image pyramid
- Non-maximum suppression
- Hard negative mining
- Batch GPU inference

## Dataset

The training pipeline uses the Street View House Numbers (SVHN) dataset. Local preprocessing converts the original `.mat` files into NumPy arrays used by the dataloaders.

- Preprocessing utility: `python -m src.utils.prepare_svhn_arrays`
- Expected local dataset path: `data/format2/`

## Results

| Model | Test Accuracy |
| --- | ---: |
| Custom CNN | 92.33% |
| WideResNet | 96.35% |
| VGG16 Transfer Learning | 88.41% |

Although WideResNet achieved the best SVHN classification accuracy, the VGG16 transfer-learning model was often more robust during full-scene detection on natural images.

## Learning Curves

The README now uses the same figures referenced in the final report.

![Custom CNN Learning Curve](docs/images/custom_cnn_learning_curve.png)
![WideResNet Learning Curve](docs/images/wide_resnet_learning_curve.png)
![VGG16 Learning Curve](docs/images/vgg16_learning_curve.png)

## Example Detection Images

![Detection Example 1](docs/images/detection_example_1_report.png)
![Detection Example 2](docs/images/detection_example_2_report.png)
![Detection Example 14](docs/images/detection_example_14_report.png)

## Additional Qualitative Results

![Detection Example 10](docs/images/detection_example_10_report.png)
![Detection Example 11](docs/images/detection_example_11_report.png)
![Detection Example 12](docs/images/detection_example_12_report.png)

## Architecture Overview

```mermaid
flowchart LR
    A[Input Natural Image] --> B[Multi-Scale Image Pyramid]
    B --> C[MSER Region Proposals]
    C --> D[Geometric Filtering]
    D --> E[32x32 ROI Crops]
    E --> F[CNN Classifier]
    F --> G[Background Rejection]
    G --> H[Non-Maximum Suppression]
    H --> I[Final Digit Detections]
```

## Repository Structure

```text
src/
  models/       neural network architectures and model factory
  training/     dataloaders, training loop, training entry point
  inference/    inference scripts and model comparison utilities
  detection/    MSER proposal generation and NMS pipeline
  utils/        config, preprocessing, plotting, and helper scripts
docs/
  final_report.pdf
  images/
run.py
train_main.py
requirements.txt
```

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Download SVHN into `data/format2/`
3. Convert `.mat` files: `python -m src.utils.prepare_svhn_arrays`
4. Train a model: `python train_main.py --model vgg16`
5. Run inference: `python run.py --model vgg16 --input-dir data/grading`

## Notes

- Large datasets, checkpoints, local environments, and generated outputs are intentionally excluded from version control.
- The final report is available at [docs/final_report.pdf](docs/final_report.pdf).
- Selected qualitative detection outputs are included under `docs/images/`.
