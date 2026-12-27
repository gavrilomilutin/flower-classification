# Flower Classification with CNNs — Model Comparison

A university computer vision project that trains and compares three neural networks on a 5-class flower image classification task. The RGB CNN is then quantized to INT8 to measure the size, speed and accuracy trade-off, as part of the side project.

\---

## Dataset

**Source:** [TF Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) / [Kaggle Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

|Class|Approx. images|
|-|-|
|Daisy|764|
|Dandelion|1052|
|Rose|784|
|Sunflower|733|
|Tulip|984|

\~4 300 images total at 320×240 resolution. Split: **80% train / 20% validation** (validation also used as test set given the small dataset size).

\---

## Models

### 1 — RGB CNN (from scratch)

A custom VGG-style network trained on full-colour images. This is the main *challenger* model.

### 2 — Grayscale CNN (from scratch)

Identical architecture to the RGB model, but with a single input channel. Any accuracy difference between Model 1 and 2 directly measures how much colour contributes to the task.

### 3 — ResNet18 (transfer learning, benchmark)

A ResNet18 pretrained on ImageNet with its classification head replaced by a new `Linear(512, 5)` layer. The backbone is frozen; only the head is trained. This serves as the *benchmark* — an upper bound that the from-scratch models are compared against.

\---

## Architecture — FlowerCNN

All convolutional layers use **3×3 filters** with `padding=1` and `stride=1`, following the VGG design principle (Simonyan \& Zisserman, 2014): stacking small filters achieves the same receptive field as a single large one, while using fewer parameters and adding extra non-linearities.

```
Input  (32, C, 224, 224)          C = 3 for RGB, C = 1 for Grayscale
         │
  Conv 3×3 →  16 ch  + BN + ReLU   (32, 16, 224, 224)
  Conv 3×3 →  32 ch  + BN + ReLU   (32, 32, 224, 224)
  MaxPool 2×2                       (32, 32, 112, 112)
         │
  Conv 3×3 →  64 ch  + BN + ReLU   (32, 64, 112, 112)
  Conv 3×3 → 128 ch  + BN + ReLU   (32, 128, 112, 112)
  MaxPool 2×2                       (32, 128,  56,  56)
         │
  Conv 3×3 → 256 ch  + BN + ReLU   (32, 256,  56,  56)
  Conv 3×3 → 512 ch  + BN + ReLU   (32, 512,  56,  56)
  MaxPool 2×2                       (32, 512,  28,  28)
         │
  AdaptiveAvgPool → (1, 1)          (32, 512,   1,   1)
  Flatten                           (32, 512)
         │
  Linear 512 → 128 + ReLU
  Dropout (0.5)
  Linear 128 → 5                    raw logits
```

**Design notes:**

* **BatchNorm** follows every convolution — stabilises training and acts as a regulariser.
* **MaxPool after every two convolutions**, not every one. Early experiments with per-layer pooling caused underfitting by discarding spatial information too aggressively.
* **AdaptiveAvgPool2d((1,1))** collapses any spatial size to a fixed 512-d vector, decoupling the classifier from input resolution.
* **Dropout (0.5)** in the classifier head is the primary regularisation mechanism.

\---

## Preprocessing

### Training (augmentation)

|Transform|Value|Purpose|
|-|-|-|
|`Resize(240)`|—|Overshoots target size|
|`RandomCrop(224)`|—|Random translation; preserves aspect ratio|
|`RandomHorizontalFlip`|p = 0.5|Left-right symmetry|
|`RandomRotation`|±15°|Viewpoint robustness|
|`ColorJitter`|b/c/s = 0.2|Photometric invariance|
|`Normalize`|ImageNet µ, σ|Stable gradient scale|

For the **grayscale** pipeline, `ColorJitter` is applied *before* `Grayscale()` — while the image still has 3 channels — because saturation jitter is undefined on a single channel.

### Validation (deterministic)

`Resize(240)` → `CenterCrop(224)` → `Normalize`. No augmentation; the same crop strategy as training but without randomness, so the validation distribution matches training without leaking stochasticity.

> \*\*Why not `Resize((224, 224))` directly?\*\* A direct resize squashes the 320×240 aspect ratio to a square, producing stretched images the model has never seen during training. This caused a \~6 pp accuracy drop in early experiments.

\---

## Training setup

|Setting|Value|
|-|-|
|Optimizer|Adam|
|Learning rate|1e-3|
|Weight decay|1e-4|
|Epochs|50 (RGB/Gray), 20 (ResNet18)|
|Batch size|32|
|Loss|`CrossEntropyLoss`|
|LR scheduler|`ReduceLROnPlateau` — ×0.1 after 5 epochs without val accuracy improvement|
|Best model|Checkpoint saved at peak validation accuracy|

**Reproducibility:** each model is reseeded with `random.seed`, `numpy.random.seed`, and `torch.manual\_seed` immediately before construction and training. The train/val split uses a fixed `torch.Generator`; DataLoaders have their own separate generator. This isolates each model from out-of-order Jupyter cell execution, which would otherwise advance the global RNG state unpredictably.

**Hardware:** AMD Radeon RX 6600 via [torch-directml](https://github.com/microsoft/DirectML) (PyTorch DirectML backend — used instead of CUDA on AMD hardware).

\---

## Results

|Model|Val Accuracy|Parameters|
|-|-|-|
|Grayscale CNN (scratch)|\~80.8%|1,640,805|
|RGB CNN (scratch)|\~84.3%|1,641,093|
|ResNet18 (frozen backbone)|\~88.8%|11,179,077|

### Effect of colour

Moving from grayscale to RGB adds **+3.5 pp** in accuracy and macro-F1. Colour is a meaningful discriminator for this task — roses, tulips, and sunflowers especially rely on chromatic information as a primary visual signal.

### Per-class analysis — RGB CNN

**Best class: dandelion** — recall \~90% (177/198 correct). The dense, tightly-packed petal structure gives the model reliable texture cues.

**Hardest class: rose** — lowest F1. Most misclassifications go to tulips and daisies.

**Highest precision: tulip (89.3%)** — but recall is noticeably lower; 39/158 tulips are missed, most confused with roses.

### Impact of removing colour

|Class|F1 drop (RGB → Gray)|
|-|-|
|Daisy|−7.4 pp|
|Sunflower|−3.9 pp|
|Tulip|−2.1 pp|

Interestingly, rose *recall* increases without colour — the model is forced to rely more on petal shape. However, rose precision drops (other flowers get incorrectly labelled as roses more often).

### ResNet18 benchmark

F1 scores are much more uniform across all five classes, showing the pretrained backbone generalises more evenly than random initialisation. The biggest advantage over the RGB CNN is on **roses (+9 pp F1)**, suggesting that ImageNet features are especially effective at separating visually similar flowers. Despite having \~6.8× more parameters, the ResNet18 gap is only 4.5 pp over the RGB CNN — a competitive result for a from-scratch model of this depth.

\---
 
## Post-training quantization (INT8)
 
After training, the RGB CNN is quantized to 8-bit integers to measure the trade-off between size, CPU speed and accuracy. This is *static post-training quantization*: no retraining, only a short calibration pass.
 
**Pipeline** (PyTorch eager-mode `torch.ao.quantization`, `fbgemm` backend):
 
1. **Fuse** every Conv + BatchNorm + ReLU block (and the Linear + ReLU in the classifier) into a single layer.
2. **Calibrate** on 256 *training* images so the value range of each layer's activations can be measured. The validation set is not used.
3. **Convert** the weights (per-channel) and activations to INT8.
 
| Model | Val accuracy | Size | CPU latency (ms / image) |
|---|---|---|---|
| FP32 | 84.3% | 6.59 MB | 37.4 |
| FP32, fused | 84.3% | 6.56 MB | 35.9 |
| INT8 | 83.4% | 1.68 MB | 14.3 |
 
- **Size:** 3.9× smaller, as expected from storing 8-bit instead of 32-bit weights.
- **Speed:** ~2.6× faster than FP32 on the CPU. Fusing BatchNorm alone gains only ~4%, so nearly all of the speedup comes from INT8 arithmetic (~2.5× versus the fused FP32 model).
- **Accuracy:** about 1 pp lower (84.3% → 83.4%). INT8 and FP32 predict the same class on 97.3% of the 864 validation images.
 
Latency is the median time to classify one 224×224 image (batch size 1) on the CPU. PyTorch's quantized kernels run on the CPU only, so the GPU is not used in this experiment.
 
\---
 
## Repository structure

```
├── CNN\_Projekat\_Final.ipynb   # Main notebook — training, evaluation, plots
├── flower\_cnn\_rgb.pt          # Saved RGB CNN weights
├── flower\_cnn\_gray.pt         # Saved Grayscale CNN weights
├── flower\_resnet18\_transfer.pt# Saved ResNet18 weights
└── README.md
```

\---

## How to run

```bash
# 1. Install dependencies
pip install torch torchvision torch-directml matplotlib seaborn scikit-learn

# 2. Download the dataset and set base\_path in the notebook
#    Expected layout:
#    flowers/
#      daisy/       \*.jpg
#      dandelion/   \*.jpg
#      roses/       \*.jpg
#      sunflowers/  \*.jpg
#      tulips/      \*.jpg

# 3. Open and run the notebook top to bottom
jupyter notebook CNN\_Projekat\_Final.ipynb
```

> If you are on CUDA (NVIDIA GPU), replace `torch\_directml` with `torch.device("cuda")`.  
> For CPU-only, use `torch.device("cpu")` — training will be significantly slower.

\---

## References

1. Krizhevsky, A., Sutskever, I. \& Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. NeurIPS 2012.
2. Simonyan, K. \& Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition.*

