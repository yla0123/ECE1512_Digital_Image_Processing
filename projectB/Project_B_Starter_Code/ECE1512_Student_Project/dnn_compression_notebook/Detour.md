# DNN Compression Notebook: Summary and Discussion

## What this notebook does

`DNN_Compression_Student.ipynb` is a teaching notebook for **learned lossy image compression**. It trains a small neural network to turn an RGB image into a grid of discrete codebook symbols, stores those symbols in a compressed bitstream, and uses a decoder network to reconstruct the image.

The central goal is a rate--distortion trade-off:

- **Distortion**: make the reconstructed image close to the original.
- **Rate**: use predictable codebook symbols so fewer bits are needed to store them.

It then compares the trained neural compressor with JPEG at several quality settings using PSNR, SSIM, and actual bits per pixel (bpp).

## Important current-state note

The notebook is a partially completed student exercise. The soft vector quantizer in Step 2 has been implemented and its displayed checks pass. However, the `psnr_per_image` and `ssim_per_image` functions in the current file still contain TODO placeholders and return `0`. Consequently, running the notebook as it currently stands will fail the metric-validation cell before training.

The repository does contain a completed run in `dnn_compression_notebook/runs/solution_larger_20261125_164657_488745`. The results discussed below come from that saved run; they should be treated as results produced with a working metric implementation, not as output that can be reproduced by rerunning the unmodified notebook.

## Step-by-step walkthrough

### 0. Setup and data

The notebook imports PyTorch, Pillow, NumPy, and Matplotlib, then imports local helper modules for data loading, the compression model, training, validation, checking, and bitstream coding.

It expects image patches under `data_1um_bicubic`. The shown configuration fixes the random seed to 1512 and uses 64 x 64 RGB crops in batches of 32. It uses:

- 1,024 training images;
- 128 validation images;
- 256 held-out test images (a fixed slice of the test split).

The first cell also displays four training examples, which is a simple check that the image loader and tensor layout `[batch, channel, height, width]` are correct.

### 1. Choose the compression model configuration

The active configuration is named `larger`:

| Setting | Value | Meaning |
|---|---:|---|
| Encoder/decoder width | 64 | Number of feature channels in the main network |
| Latent dimension | 16 | Length of each latent vector |
| Downsampling levels | 1 | Reduces each image dimension by 2; a 64 x 64 image produces a 32 x 32 latent grid |
| Codebook size | 256 | Number of discrete vectors/symbols available |
| Straight-through estimator | enabled | Uses hard codewords in the forward pass while retaining soft-path gradients |
| Epochs | 40 | Number of training passes over the training subset |
| Learning rate | 0.0002 | Adam optimization step size |
| Rate weight | 0.0001 | Strength of the compression-rate penalty |

The model has 195,987 trainable parameters. For one image, the encoder produces a tensor of shape `[1, 16, 32, 32]`; therefore it selects one of 256 codewords for each of 1,024 latent positions.

### 2. Implement differentiable soft vector quantization

Ordinary vector quantization selects the nearest codeword with `argmin`. That operation is not differentiable, so it cannot directly train the encoder with gradient descent.

The student implementation calculates squared distances from each latent vector to each codebook vector using

`||z - e||^2 = ||z||^2 + ||e||^2 - 2 z^T e`.

This matrix form avoids building a very large `[number of vectors, codewords, latent dimension]` tensor. It then:

1. divides negative distances by a positive temperature;
2. applies a softmax across codewords to obtain probabilities;
3. forms a differentiable weighted average of the **codeword vectors**.

At low temperature, the nearest vector receives nearly all probability, so the soft output approaches nearest-neighbour quantization. At high temperature, assignments become more uniform and the output becomes a broad mixture of codewords. Averaging codeword indices would be meaningless because an index is only a label; averaging the vectors combines actual latent-space locations.

### 3. Verify the quantizer and the pipeline

The supplied checks validate distance values, probability normalization, low- and high-temperature behavior, and gradients using finite differences. They also test the full encode/compress/decompress path, including an image whose height and width are not divisible by the downsampling factor.

The displayed output confirms that these checks passed. This is particularly important because a quantizer can have the right tensor shapes while accidentally detaching gradients and preventing the encoder from learning.

### 4. Implement and validate PSNR and SSIM

The next two functions are intended to provide per-image image-quality metrics:

- **PSNR** converts per-image mean squared error to decibels. Higher is better.
- **SSIM** measures structural similarity using an 11 x 11 Gaussian window (sigma 1.5) on RGB tensors scaled to `[0, 1]`. Higher is better; 1 is ideal.

The following cell compares both student functions against reference results and ensures that they operate per image rather than averaging an entire batch too early. These functions are then passed into training evaluation and JPEG comparison.

In this checkout, these two functions are unfinished. Completing them is required before a clean rerun.

### 5. Define the rate--distortion training objective

Training minimizes

`loss = MSE(original, reconstruction) + rate_weight * soft_rate`.

The model learns a categorical prior over codebook entries. A codeword that the prior considers likely costs fewer estimated bits than an unlikely one. During training, the rate is the probability-weighted code length under soft assignments. At validation and test time, the model uses hard nearest-codeword assignments.

Gradients from reconstruction affect the encoder, decoder, and codebook. Gradients from the rate term affect the encoder through soft probabilities, the codebook, and the learned prior. Raising the rate weight usually improves compressibility but lowers image fidelity because the model is encouraged to reuse fewer or more predictable symbols. A collapsed codebook would show only a small fraction of entries selected and would usually reduce reconstruction quality.

### 6. Train and select a checkpoint

The notebook can initialize the codebook with an eight-epoch, training-only warm start. It then trains for 40 epochs while geometrically lowering temperature. Gradient clipping limits the total gradient norm to 1.

Each epoch records soft training loss and hard-validation MSE, PSNR, SSIM, estimated bpp, and rate--distortion loss. The best checkpoint is selected using the lowest hard validation loss, not test results.

For the saved run, the selected checkpoint was **epoch 37**. The warm start used 32,768 latent vectors and chose an initial temperature of approximately 0.02995; training annealed it to approximately 0.00599.

### 7. Tune on validation data

The notebook recommends varying one factor at a time: final temperature, rate weight, codebook size, network width, latent dimension, or downsampling levels. An optional sweep runs rate weights of 0, 0.001, and 0.01 and plots validation PSNR versus estimated bpp.

This is the proper point for model selection. Different rate weights optimize different objectives, so their raw losses should not be compared directly; their quality/rate trade-off should be compared instead.

### 8. Evaluate once on the held-out test set

After choosing a checkpoint using validation data only, the notebook evaluates it on the 256-image test subset. It saves test metrics, visualizes original and hard-reconstructed images, and plots codeword usage for a displayed batch.

The model is in evaluation mode here, so it uses actual nearest codewords rather than the soft mixtures used for learning.

### 9. Save actual bitstreams and compare with JPEG

For every test image, the notebook:

1. encodes the image into nearest-codeword indices;
2. packs and zlib-compresses those indices into an `.ecvq` bitstream;
3. decodes the saved bitstream and verifies that it matches the model's hard reconstruction;
4. measures the compressed latent payload size;
5. creates JPEG versions at qualities 1, 10, 20, 30, 50, 70, and 90; and
6. writes rate--distortion and rate--SSIM plots.

The `.ecvq` header contains the original and latent shapes, the codeword bit width, and a checkpoint fingerprint. The shared learned model/checkpoint size is deliberately excluded from DNN bpp; JPEG bpp includes the full JPEG file. This makes the rate definitions useful for this experiment but not a complete deployment-cost comparison.

### 10. Final visualization

The final cell decodes the actual saved `.ecvq` file, then shows it alongside the original and JPEG Q10. It includes a zoomed DNN view and equal-scale error maps so the visible differences are not selected in favour of either method.

## Saved-run results

### Held-out test metrics

| Metric | Result |
|---|---:|
| MSE | 0.000922 |
| PSNR | 31.50 dB |
| RGB SSIM | 0.9103 |
| Estimated rate | 1.9442 bpp |
| Rate--distortion loss | 0.001116 |

The test results are close to the selected epoch's validation result (31.59 dB PSNR, 0.9106 SSIM, and 1.9423 estimated bpp), which is encouraging: this small held-out sample does not show a large validation-to-test generalization gap.

### Actual-rate JPEG comparison

| Method | Actual bpp | Mean PSNR | Mean SSIM |
|---|---:|---:|---:|
| DNN | 1.2665 | 31.50 dB | 0.9103 |
| JPEG Q1 | 1.5013 | 21.11 dB | 0.5599 |
| JPEG Q10 | 1.7551 | 26.79 dB | 0.7651 |
| JPEG Q20 | 2.0389 | 29.48 dB | 0.8326 |
| JPEG Q30 | 2.2831 | 30.86 dB | 0.8640 |
| JPEG Q50 | 2.6785 | 32.46 dB | 0.8954 |
| JPEG Q70 | 3.1971 | 34.12 dB | 0.9192 |
| JPEG Q90 | 4.9683 | 37.47 dB | 0.9563 |

The DNN used 218 of 256 codewords over the test set. All 256 saved DNN payloads used zlib rather than the optional arithmetic-context coding modes.

## Discussion of the results

The trained DNN achieves 31.50 dB PSNR and 0.910 SSIM while using 1.2665 latent-payload bpp. On this set of operating points, it produces better PSNR and SSIM than JPEG Q30 while using substantially fewer bits (1.27 versus 2.28 bpp). It also substantially outperforms JPEG Q10 and Q20, although those JPEG settings are still larger files than the DNN result.

JPEG Q50 has a higher PSNR (32.46 dB) and lower SSIM (0.895) than the DNN: this illustrates why both metrics matter. The DNN's reconstruction is structurally more similar on average, whereas Q50 has lower mean squared pixel error. JPEG Q70 and Q90 are clearly higher-fidelity settings, but they require roughly 2.5x and 3.9x as many actual bits as the DNN result, respectively.

The estimated DNN rate (1.944 bpp) is noticeably higher than its measured payload rate (1.2665 bpp). This is expected because the training objective uses a simple independent learned categorical prior as a differentiable estimate of code length, while the saved symbols are then compressed by zlib, which can exploit patterns the training-rate estimate does not model. Therefore estimated bpp is useful for optimization and validation comparisons but is not a substitute for measuring the bitstream.

There are also limits to the claim. The comparison uses one trained architecture, a limited 256-image test subset, and JPEG qualities that do not land at identical bitrates. Further, the DNN rate excludes the shared checkpoint while JPEG uses complete file bytes. The proper conclusion is that this particular learned compressor is competitive at its measured low-rate operating point, not that it universally dominates JPEG.

The most useful next experiments would be to complete the metric TODOs, run the prescribed validation sweep, compare models at matched actual bitrates, and test whether a learned entropy/context coder reduces the gap between estimated and actual DNN rate.

## Related artifacts

- Notebook: `dnn_compression_notebook/DNN_Compression_Student.ipynb`
- Saved metrics: `dnn_compression_notebook/runs/solution_larger_20261125_164657_488745/test_metrics.json`
- JPEG comparison: `dnn_compression_notebook/runs/solution_larger_20261125_164657_488745/jpeg_comparison/summary.json`
- Figures: `learning_curves.png`, `validation_ssim.png`, `reconstructions.png`, `rate_distortion.png`, and `decoded_image_comparison.png` in the same run directory.
