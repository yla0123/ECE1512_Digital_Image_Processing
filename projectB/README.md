# ECE1512 Project B - DNN-Based Image Compression

*ECE1512 Digital Image Processing, University of Toronto*

## Project overview

This project investigates learned lossy image compression using deep neural networks (DNNs). The goal is to learn an efficient representation of RGB histopathology images that preserves reconstruction quality while reducing the number of bits required to store and transmit each image.

I implemented a simplified rate-distortion vector quantization (RDVQ) pipeline in PyTorch, evaluated its performance against conventional JPEG compression, and investigated how the codebook size, rate multiplier, and latent dimensionality affect the rate-distortion trade-off.

Project B was completed as a team project. The JPEG restoration portion was completed by my teammate. This README describes my compression contribution.

## What was provided

The [course starter package](Project_B_Starter_Code/ECE1512_Student_Project/) provided a guided compression assignment, the ADPPatches histopathology image dataset, and supporting PyTorch modules. The compression framework includes:

- [Compression notebook](Project_B_Starter_Code/ECE1512_Student_Project/dnn_compression_notebook/DNN_Compression_Student.ipynb) with student implementation tasks for differentiable vector quantization and image-quality metrics.
- `model.py` for the convolutional encoder-decoder, trainable codebook, hard quantization, and learned categorical prior.
- `data.py`, `engine.py`, `checks.py`, and `warm_start.py` for data loading, training, validation, implementation checks, and initialization.
- `codec.py`, `arithmetic.py`, `entropy_context.py`, and `comparison.py` for bitstream encoding, decoding, and JPEG comparison.
- A [dependency list](Project_B_Starter_Code/ECE1512_Student_Project/requirements.txt) and the prepared train, validation, and test splits.

The [compression module directory](Project_B_Starter_Code/ECE1512_Student_Project/dnn_compression_notebook/) contains the supplied supporting code alongside my completed notebook and experiments.

## My contributions

### 1. Differentiable vector quantization

I completed the `soft_quantize` implementation, including:

- Computing squared Euclidean distances between each latent feature vector and every vector in the learned codebook using matrix multiplication.
- Calculating differentiable soft assignment probabilities with a temperature-scaled softmax over negative distances.
- Forming soft quantized representations as probability-weighted averages of codebook vectors.
- Verifying the quantizer's numerical behavior, probability normalization, temperature sensitivity, and gradients using the supplied checks.

I used the straight-through estimator (STE) in the provided model so hard nearest-codeword assignments are used during the forward pass, while gradients flow through the soft quantized vectors during backpropagation.

### 2. Image-quality metrics and training

I implemented per-image peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) in the notebook. The SSIM implementation uses an 11 x 11 Gaussian window with standard deviation 1.5 and computes local RGB image statistics.

I trained and evaluated the simplified RDVQ model, selected checkpoints based on hard-quantized validation rate-distortion loss, and measured the actual compressed bitstream sizes. I also compared the reconstructed images and absolute RGB error maps against JPEG.

### 3. Research and ablation study

I reviewed classical transform coding and learned compression approaches, including End-to-End Optimized Image Compression, joint autoregressive and hierarchical priors, ELIC, and differentiable vector quantization (RDVQ).

To examine the proposed codec's behavior, I conducted a rate-weight validation sweep and an ablation study that varied the codebook size, rate multiplier, and latent dimension individually. Each model was evaluated on the same 256 held-out test crops.

## Compression pipeline

The implemented pipeline uses a compact convolutional encoder-decoder, a learned codebook, and a trainable categorical probability model.

```text
64 x 64 RGB image
        |
Convolutional encoder (one downsampling stage)
        |
32 x 32 x 16 latent feature grid
        |
Vector quantization (256 codewords)
        |
32 x 32 hard codebook indices
        |
Entropy coding and bitstream storage
        |
Bitstream decoding and shared codebook lookup
        |
Convolutional decoder
        |
Reconstructed 64 x 64 RGB image
```

The reference encoder uses a stride-2 convolution, SiLU activation, a residual block, and a 1 x 1 convolution to reduce the latent dimension. The decoder uses the shared codebook to reconstruct latent vectors from the transmitted indices and recovers the RGB image.

The simplified entropy model learns one categorical distribution over the codebook indices. The reported experiments used Zlib to compress the actual index bitstream. The encoder, decoder, codebook, and categorical probability model are optimized jointly using the rate-distortion objective:

`Loss = MSE(original, reconstruction) + λ × estimated BPP`

The rate multiplier `λ` determines how strongly the model prioritizes the estimated coding cost. The straight-through estimator and soft assignment probabilities allow reconstruction and rate gradients to influence the encoder during training.

## Experimental setup

The supplied dataset contains 12,616 training, 1,576 validation, and 1,576 test patches. For the reported compression experiments, I used a fixed subset of 1,024 training samples, 128 validation samples, and 256 held-out test samples, each cropped to 64 x 64 RGB pixels.

| Reference setting | Value |
| --- | ---: |
| Model width | 64 |
| Latent dimension (`D`) | 16 |
| Codebook size (`K`) | 256 |
| Downsampling levels | 1 |
| Rate multiplier (`λ`) | 0.0001 |
| Initial / final temperature | 0.03002 / 0.00600 |
| Quantization strategy | Straight-through estimator |
| Entropy coder | Zlib |
| Warm-start / training epochs | 8 / 40 |
| Optimizer | Adam |
| Learning rate | 0.0002 |
| Batch size | 32 |
| Random seed | 1512 |

The lowest hard-quantized rate-distortion loss on the validation set determined the selected checkpoint. PSNR, SSIM, and bits per pixel (BPP) were measured on the held-out test set.

## Results

### Reference model versus JPEG

The learned compression model achieved **31.71 dB PSNR and 0.912 SSIM at 1.544 BPP** on 256 test images. This is the complete-bitstream rate reported in Table VII of the project report, including the compressed latent payload and bitstream headers. The shared trained model and codebook are assumed to be available at the sender and receiver, so their storage cost is excluded.

The table below summarizes the rate-distortion comparison plotted in Figure 5 of the report, using the corresponding saved comparison measurements for all JPEG qualities.

| Compression method | Complete BPP | Mean PSNR (dB) | Mean SSIM |
| --- | ---: | ---: | ---: |
| JPEG Q1 | 1.501 | 21.11 | 0.560 |
| JPEG Q10 | 1.755 | 26.79 | 0.765 |
| JPEG Q20 | 2.039 | 29.48 | 0.833 |
| JPEG Q30 | 2.283 | 30.86 | 0.864 |
| **DNN (reference)** | **1.544** | **31.71** | **0.912** |
| JPEG Q50 | 2.679 | 32.46 | 0.895 |
| JPEG Q70 | 3.197 | 34.12 | 0.919 |
| JPEG Q90 | 4.968 | 37.47 | 0.956 |

Compared with JPEG Q30, the DNN achieved:

- **32.4% lower complete bitrate** (2.283 to 1.544 BPP).
- **0.85 dB higher PSNR** (30.86 to 31.71 dB).
- **0.048 higher SSIM** (0.864 to 0.912).

The reference model's estimated bitrate was 1.942 BPP, and its compressed payload alone was 1.281 BPP. Across the test set, 215 of the 256 available codewords were used (84.0% utilization). The difference between estimated and actual rates reflects the simplified independent categorical prior and the ability of Zlib to exploit patterns in the index stream.

### Qualitative comparison

In the reconstruction example reported in Figure 6, DNN compression achieved 29.99 dB PSNR and 0.949 SSIM, compared with 25.01 dB and 0.816 SSIM for JPEG Q10. The DNN more successfully preserved the overall tissue structure and colors, although some fine details remained blurred. The JPEG reconstruction exhibited visible blocking artifacts.

### Ablation study

The following results are reproduced from Table VII of the project report. Each experiment changes one parameter from the reference configuration while keeping the dataset splits, random seed, and remaining configuration fixed. All actual BPP values include the complete compressed bitstream.

| Configuration | Estimated BPP | Complete BPP | PSNR (dB) | SSIM | Codebook utilization (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference (`K=256`, `λ=1e-4`, `D=16`) | 1.942 | 1.544 | **31.71** | **0.912** | 84.0 |
| `K=64` | 1.449 | 1.461 | 30.57 | 0.901 | 96.9 |
| `K=128` | 1.693 | 1.730 | 31.23 | 0.905 | 89.1 |
| `λ=1e-3` | 1.920 | 1.460 | 31.49 | 0.911 | 80.9 |
| `λ=1e-2` | 1.856 | **1.216** | 30.60 | 0.903 | 59.0 |
| `D=4` | 1.950 | 1.522 | 31.48 | 0.909 | 88.3 |
| `D=8` | 1.942 | 1.520 | 31.39 | 0.908 | 85.2 |

Key findings:

- **Codebook size:** increasing `K` improved PSNR and SSIM, while actual BPP depended on the distribution and arrangement of the chosen indices. The 128-entry codebook required more bits than the 256-entry reference, despite its lower reconstruction quality.
- **Rate multiplier:** increasing `λ` to 0.01 produced the lowest complete bitrate of 1.216 BPP, a 21.3% reduction from the reference, with a 1.11 dB decrease in PSNR. Codebook utilization fell to 59.0% as the model favored a smaller set of frequently used entries.
- **Latent dimension:** changing `D` produced comparatively small changes in reconstruction quality. The indices retain the same fixed-length representation when the codebook size and spatial latent grid remain fixed, so reducing the vector dimension had a limited effect on bitrate.

## Conclusion

The simplified learned codec achieved a favorable rate-distortion trade-off on the tested histopathology patches, outperforming JPEG Q30 on bitrate, PSNR, and SSIM. The reference configuration provided the highest reconstruction quality among the tested DNN settings, while increasing the rate multiplier offered the greatest reduction in actual bitrate.

The experiments were limited to small image crops drawn from the same dataset and changed one parameter at a time. Further work could explore larger images, other datasets, combined hyperparameter tuning, and context-dependent entropy models to improve coding efficiency and assess generalization.

## Getting started

From the repository root, install the shared project dependencies and launch JupyterLab from the compression module:

```bash
cd projectB/Project_B_Starter_Code/ECE1512_Student_Project
python -m pip install -r requirements.txt
cd dnn_compression_notebook
python -m jupyterlab
```

Obtain the course-provided ADPPatches image data separately and place the prepared splits alongside the `dnn_compression_notebook` directory:

```text
ECE1512_Student_Project/
├── data_1um_bicubic/
│   ├── train/
│   ├── val/
│   └── test/
└── dnn_compression_notebook/
    └── DNN_Compression_Student.ipynb
```

Open [DNN_Compression_Student.ipynb](Project_B_Starter_Code/ECE1512_Student_Project/dnn_compression_notebook/DNN_Compression_Student.ipynb), use the `larger` configuration with seed `1512`, and run the notebook in order. Leave `REUSE_CHECKPOINT = None` to train from scratch. The optional sweep and ablation experiments train additional models and can take considerably longer than the reference run.

The large image dataset, generated run outputs, and model checkpoints are stored separately. The source notebook and supporting compression code are included here.
