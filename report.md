# Final Report: Practical Customization in Deep Learning on Intel Image Classification
**Carl Megibow | DSCI 619 Deep Learning | Module 8**

## 1. Design choices
**Task and data.** The dataset has six scene classes (buildings, forest, glacier, mountain, sea and street). I split `seg_train` with a stratified, seeded 10% hold-out into 12,630 training and 1,404 validation images and used the 3,000 `seg_test` images for testing. Every image is resized to 256, center-cropped to 224 and normalized with ImageNet statistics.

**Custom components.** Swish with a learnable beta and HardSwish with a custom backward pass give smooth activations to compare with ReLU. `ResidualConv` and `SqueezeExcite2d` add a skip connection and channel gating, which from what I can tell suit scene images, where color and texture cues spread across the frame. Label smoothing and focal loss test whether softer targets or down-weighting easy images help classes that look alike.

**Hyperparameters.** AdamW with a learning rate of 3e-3, weight decay of 5e-4, OneCycleLR, 12 epochs, a batch size of 64 and gradient clipping at 5 for the models built from scratch. The transfer runs used 6 epochs, 1e-3 for the frozen backbone and 3e-4 for the full fine-tune. The one-cycle schedule fits a short epoch budget into one Kaggle session, and the lower fine-tune rate keeps updates to the pretrained weights small. I ran each setting once and did not search over them.

**Evaluation rule.** Validation macro-F1 chooses the epoch and the final model. The test set is used once per run.

## 2. Ablation tables and takeaways
**Table 1. Baseline, augmentation and transfer learning**

| Run | Trainable params | Test acc | Test macro-F1 |
|---|---|---|---|
| baseline_cnn | 390,438 | 0.8887 | 0.8905 |
| aug_cnn | 390,438 | 0.8750 | 0.8769 |
| tl_frozen | 3,078 | 0.9110 | 0.9128 |
| tl_finetune | 11,179,590 | 0.9317 | 0.9326 |

**Table 2. The three ablations**

| Ablation | Variant | Test macro-F1 | Val macro-F1 |
|---|---|---|---|
| Activation | ReLU | 0.9030 | 0.9064 |
| Activation | Swish | 0.9090 | 0.9143 |
| Activation | HardSwish | 0.9073 | 0.9152 |
| Loss | Cross-entropy (the Swish run) | 0.9090 | 0.9143 |
| Loss | Label smoothing (epsilon 0.1) | 0.9050 | 0.9167 |
| Loss | Focal (gamma 2) | 0.9021 | 0.9141 |
| Layers | With ResidualConv + SE | 0.9090 | 0.9143 |
| Layers | Without (widened to match parameters) | 0.8834 | 0.8915 |

**What helped and why.** Transfer learning helped most. Fine-tuning ResNet-18 reached 0.9326, which is 2.4 points above the best network built from scratch (0.9090) and 2.0 points above the frozen backbone (0.9128). The residual and SE blocks added 2.6 points over the wider model without them. One test accuracy near 0.91 on 3,000 images has a standard error of about 0.5 points, and the gap between two runs carries about 0.7, so all three gaps are larger than the noise level. Augmentation lowered the baseline by 1.4 points, which is also larger than the noise level. The activation spread (0.6 points) sits inside it, and the loss spread (0.7 points) sits at its edge, so from what I can tell neither the activation nor the loss changed the score by a measurable amount with one seed per run.

## 3. Error analysis and recommendations
**Error analysis.** The weakest class was glacier (F1 0.8849), followed by mountain (0.8981), and the strongest was forest (0.9937). The largest confusion was glacier predicted as mountain (66 images), with mountain predicted as glacier adding 29. Buildings predicted as street came next (48 images). The saved image grid shows the first 12 errors by test set index, and all 12 are buildings images, mostly street-level scenes with cars, paved roads and narrow corridors between facades, which from what I can tell overlap with the street class. The grid contains no glacier or mountain errors, so for that pair I rely on the counts and cannot say which cues drive them.

**Mobile or embedded device.** The baseline CNN. It is the smallest model at 1.56 MB, runs at 24.4 images per second on the Kaggle CPU and scored 0.8905 test macro-F1. The fine-tuned ResNet-18 scored 4.2 points higher, at about 29 times the file size and a CPU speed about 30% lower. The Kaggle CPU is not a phone, so I use those speeds only to rank the models.

**Desktop or server.** The fine-tuned ResNet-18. It has the highest validation macro-F1 (0.9482) and test macro-F1 (0.9326), a top-5 accuracy of 1.0000, and it trained in 3.4 minutes. Its 44.7 MB size and CPU speed matter less on a server, where it ran at about 1,033 images per second on the GPU.

**Next steps.** Repeat each configuration with several seeds so every gap has a measured noise level. Sample the misclassified-image grid across the top confusion pairs and add augmentation or higher-resolution crops aimed at glacier and mountain. Add a pretrained mobile-oriented network such as MobileNetV3, and test quantization or distillation to shrink the model for the device.
