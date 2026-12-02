# Project A - CNN from Scratch (CIFAR-10 Image Classifier)

**Project declared: Project A - CNN from Scratch** (Deep Learning, Practical Report 4). Project B is not attempted.

> Status note: the notebook was written and its code logic was smoke-tested on small random data, but it has **not yet been run on the real CIFAR-10 dataset**. The results table and plots below are filled in after you run the notebook. Do not publish this README with the placeholders still in it.

## Project Overview

This project builds and trains convolutional neural networks on CIFAR-10 using TensorFlow/Keras. It follows the PR 4 task sheet in six task groups: data loading and EDA, convolution/padding/strides, pooling and architectures (including LeNet-5), backpropagation and training, data augmentation, and transfer learning with MobileNetV2 plus a residual block.

## Dataset

- **CIFAR-10** (Canadian Institute For Advanced Research), loaded with `tensorflow.keras.datasets.cifar10`.
- 60,000 colour images, 32 x 32 pixels, RGB, 10 classes (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck).
- 50,000 training images and 10,000 test images (6,000 images per class in total).
- Preprocessing: pixel values divided by 255.0, labels one-hot encoded with `keras.utils.to_categorical`.

## Technologies and Libraries

Python 3, TensorFlow / Keras, NumPy, SciPy (`scipy.signal.convolve2d`), Matplotlib, pandas, scikit-learn (confusion matrix), Jupyter Notebook.

## Project Workflow

1. **A1** - Load data, check shapes, sample grid, pixel histograms before/after normalisation, one-hot labels, CNN vs ANN explanation.
2. **A2** - Manual convolution with SciPy, VALID vs SAME padding, stride 1 vs 2, 16 feature maps in a 4 x 4 grid.
3. **A3** - MaxPooling vs AveragePooling, Flatten, LeNet-5 with verified parameter count, custom VGG-style CNN (< 2 million parameters).
4. **A4** - Backpropagation explanation, training with Adam + categorical crossentropy + EarlyStopping + ReduceLROnPlateau, training curves, confusion matrix, misclassified images.
5. **A5** - Data augmentation with `ImageDataGenerator` and with Keras preprocessing layers, comparison with the model without augmentation.
6. **A6** - MobileNetV2 feature extraction (20 epochs), fine-tuning of the top 30 layers (learning rate 1e-5, 10 epochs), 6-model results table, residual block (Functional API).

## Models Implemented

| Model | Short description |
|---|---|
| LeNet-5 | Conv(6,5x5,tanh) - AvgPool - Conv(16,5x5,tanh) - AvgPool - Flatten - Dense(120) - Dense(84) - Dense(10) |
| CNN Scratch (No Aug) | VGG-style: 2 x (2 Conv + MaxPool), Conv(128), GlobalAveragePooling, Dense(256), Dense(10) |
| CNN Scratch + Aug | Same CNN trained with `ImageDataGenerator` |
| CNN + Keras Aug Layers | Same CNN with RandomFlip, RandomRotation, RandomZoom, RandomTranslation inside the model |
| MobileNetV2 Feature Extraction | Frozen ImageNet base + new Dense head, 96 x 96 inputs |
| MobileNetV2 Fine-Tuned | Top 30 base layers unfrozen, Adam lr = 1e-5 |
| Residual block | Small Functional API demo of a skip connection (not part of the results table) |

## How to Install Requirements

```
pip install -r requirements.txt
```

## How to Run the Notebook

1. Open a terminal in the project folder.
2. Start Jupyter: `jupyter notebook DL_PR4A.ipynb`
3. Choose **Kernel > Restart & Run All**. The first run downloads CIFAR-10 and the MobileNetV2 ImageNet weights, so an internet connection is needed.
4. Training takes a long time on a CPU. A GPU runtime (for example Google Colab or Kaggle) is recommended.
5. To create the HTML export: `jupyter nbconvert --to html DL_PR4A.ipynb`

The notebook saves all plots into `plots/` and the trained CNN into `trained_model.h5`.

## Results and Model Comparison

Fill this table from the `a6_results_table` output of your own run (also saved as `plots/a6_results_table.csv`).

| Model | Augmentation | Transfer Learning | Test Accuracy | Parameters |
|---|---|---|---|---|
| LeNet-5 | No | No | TO BE FILLED | TO BE FILLED |
| CNN Scratch (No Aug) | No | No | TO BE FILLED | TO BE FILLED |
| CNN Scratch + Aug (ImageDataGenerator) | Yes | No | TO BE FILLED | TO BE FILLED |
| CNN + Keras Aug Layers | Yes | No | TO BE FILLED | TO BE FILLED |
| MobileNetV2 Feature Extraction | No | Yes | TO BE FILLED | TO BE FILLED |
| MobileNetV2 Fine-Tuned | No | Yes | TO BE FILLED | TO BE FILLED |

### Plots

| File in `plots/` | Caption |
|---|---|
| `a1_sample_grid.png` | 5 sample images for each of the 10 classes |
| `a1_pixel_histograms.png` | Pixel value histograms before and after normalisation |
| `a2_manual_convolution.png` | Greyscale image and edge-detection result |
| `a2_padding.png` | Original image and zero-padded image |
| `a2_feature_maps_4x4.png` | 16 feature maps of one Conv2D layer |
| `a3_pooling_comparison.png` | Feature maps before pooling, after MaxPooling and after AveragePooling |
| `a4_training_curves.png` | Training and validation loss/accuracy with stopping epoch and LR reductions |
| `a4_confusion_matrix.png` | 10 x 10 confusion matrix on the test set |
| `a4_misclassified_images.png` | 10 misclassified test images |
| `a5_augmentation_grid.png` | Original image and 9 augmented versions |
| `a5_augmentation_comparison.png` | No augmentation vs augmentation (4 lines) |
| `a5_keras_augmentation_layers.png` | Effect of the four Keras augmentation layers |
| `a6_transfer_learning_history.png` | Feature extraction and fine-tuning history, with the fine-tuning start marked |
| `a6_results_table.png` | Results table of all 6 models |

## Project Folder Structure

```
DL_PR4A/
|-- DL_PR4A.ipynb
|-- DL_PR4A.html
|-- requirements.txt
|-- README.md
|-- trained_model.h5
`-- plots/
    `-- (all plots listed above)
```

`DL_PR4A.html` and `trained_model.h5` are created when you run the notebook and export it.

## GitHub Repository

Repository URL: `REPLACE_WITH_YOUR_PUBLIC_GITHUB_REPOSITORY_URL`

## Video

Demo video (5 to 10 minutes, face + screen): `REPLACE_WITH_GOOGLE_DRIVE_OR_YOUTUBE_UNLISTED_LINK`

File name: `DL_PR4A_YourName_GRID.mp4`
