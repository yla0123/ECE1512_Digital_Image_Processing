# ECE1512 Project A — Whole-Slide Image Multiple Instance Learning

*ECE 1512 Digital Image Processing, University of Toronto*

## Project overview

This project investigates weakly supervised classification of histopathology whole-slide images (WSIs) using Multiple Instance Learning (MIL). A WSI can contain billions of pixels, and its individual image patches typically lack annotations. In MIL, each slide is treated as a bag of patches (instances), and the model learns to predict the slide-level label from pre-extracted patch features.

The objectives were to understand existing MIL methods, implement an Attention-Based Multiple Instance Learning (ABMIL) baseline in PyTorch, and design and evaluate an extension that could capture multiple informative tissue patterns within a slide.

## What was provided

The original [course starter package](code/Project_A_Starter_Code/Project_A_Starter_Code/) is retained for reference. It includes:

- [Student notebook](code/Project_A_Starter_Code/Project_A_Starter_Code/ECE1512_ProjectA_Student.ipynb) with guided TODOs for implementing the model and training pipeline.
- [`dataloader.py`](code/dataloader.py) for HDF5 feature loading, dataset-specific splits, few-shot selection, and MIL batching.
- [`utils.py`](code/utils.py) for configuration loading, random seeding, and evaluation metrics, and [`wsi_visualization.py`](code/wsi_visualization.py) for attention visualization.
- [Configuration templates](code/config/) and [dataset metadata](code/dataset_csv/) for CAMELYON16, CAMELYON17, and BRACS.
- Pre-extracted 384-dimensional pathology patch features, supplied separately from the source code, and a [dependency list](code/requirements.txt).

The course supplied the framework and supporting utilities. The ABMIL model and core training-loop implementations were required student work.

## My contributions

### 1. Baseline model and training pipeline

In [`ECE1512_ProjectA.ipynb`](code/ECE1512_ProjectA.ipynb), I completed the guided implementation of:

- Training, validation, and test DataLoaders.
- The ABMIL model, including patch-feature projection, gated attention with tanh and sigmoid branches, softmax attention normalization, weighted feature aggregation, and slide-level classification.
- A complete supervised training and evaluation pipeline using cross-entropy loss, AdamW, backpropagation, validation-based model selection, and held-out test evaluation.
- Attention-map analysis to examine which tissue regions influence the model's predictions.

I also reviewed five MIL approaches in the report: ABMIL, CLAM, DSMIL, TransMIL, and DTFD-MIL, comparing their mechanisms and limitations.

### 2. Research extensions

I proposed two extensions to ABMIL:

- **Spatially regularized attention:** encourage nearby patches to have similar attention weights by penalizing differences between spatial neighbors. This remains a proposed future direction.
- **Multi-Head ABMIL:** learn multiple attention distributions over the same slide to capture different informative tissue patterns. I implemented and evaluated this approach in [`multi-attention.ipynb`](code/multi-attention.ipynb).

The multi-head model uses four gated-attention heads. Each patch is projected from 384 to 256 features, and each head independently produces a weighted 256-dimensional slide representation. The four representations are concatenated into a 1,024-dimensional vector for classification.

I added a diversity regularizer based on the mean cosine similarity of the six attention-head pairs. Minimizing this term encourages different attention distributions. The training objective is cross-entropy loss plus 0.1 times the diversity loss.

### 3. Experimental analysis

I evaluated both models on three datasets, investigated the effect of validation-based checkpoint selection when AUROC and F1 saturate early, and performed an ablation study to measure the effect of removing the diversity regularizer.

## Experimental setup

| Dataset | Classification task | Test split |
| --- | --- | --- |
| CAMELYON16 (C16) | Binary classification | Supplied test slides |
| CAMELYON17 (C17) | Four-class classification | Centers 3 and above |
| BRACS | Seven-class classification | Supplied CSV test split |

Both models used the same dataset splits, seed (42), and training configuration. The main experiments used 30 epochs, the AdamW optimizer, a learning rate of `1e-4`, weight decay of `1e-5`, and a batch size of 1 slide.

The original checkpoint-selection criterion maximized the sum of validation macro AUROC and macro F1. In a later experiment, lower validation loss was introduced as a tie-breaker. The test set was reserved for final evaluation.

## Results

The following tables summarize the held-out test results reported in my project report. Lower loss and higher accuracy, macro AUROC, and macro F1 are preferable.

In the standalone C16 baseline evaluation, ABMIL achieved 82.95% test accuracy and a test loss of 0.4165. The following comparison reports separate experimental runs.

### Initial ABMIL baseline versus Multi-Head ABMIL

| Dataset | Model | Test loss | Accuracy (%) | Macro AUROC | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| C16 | ABMIL | **0.3601** | **84.50** | **0.896** | **0.829** |
| C16 | Multi-Head ABMIL | 0.4167 | 82.17 | 0.870 | 0.808 |
| C17 | ABMIL | 0.6897 | 81.50 | 0.834 | **0.588** |
| C17 | Multi-Head ABMIL | **0.4928** | **83.00** | **0.889** | 0.553 |
| BRACS | ABMIL | **1.3742** | **41.86** | **0.810** | **0.352** |
| BRACS | Multi-Head ABMIL | 1.4325 | 38.37 | 0.787 | 0.311 |

The proposed model improved C17 accuracy by 1.50 percentage points and macro AUROC by 0.055, while its macro F1 decreased. ABMIL performed better across all four metrics on C16 and BRACS in this comparison.

### Improvement 1 — Checkpoint selection using validation loss

On C16, validation macro AUROC plus macro F1 reached 2.0 at epoch 2. Introducing validation loss as a tie-breaker allowed the model to select a later epoch even after these two metrics had saturated.

| Dataset | Model | Test loss | Accuracy (%) | Macro AUROC | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| C16 | ABMIL | **0.2704** | **95.35** | **0.977** | **0.950** |
| C16 | Multi-Head ABMIL | 0.3103 | 94.57 | 0.972 | 0.940 |

Both models achieved substantially better test results in this checkpoint-selection experiment. ABMIL reached 95.35% accuracy and a macro AUROC of 0.977, demonstrating that the checkpoint-selection rule can significantly affect generalization.

### Improvement 2 — Ablation without diversity regularization

The four-head architecture was retained while removing the diversity term from the training objective.

| Dataset | Test loss | Accuracy (%) | Macro AUROC | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| C16 | 0.2704 | 96.12 | 0.964 | 0.950 |
| C17 | 0.5092 | 84.00 | 0.890 | 0.648 |
| BRACS | 1.4399 | 37.21 | 0.800 | 0.328 |

The C16 model without diversity regularization achieved 96.12% accuracy, compared with 94.57% for the regularized model in the checkpoint-selection experiment, while its macro AUROC was lower. In the reported C17 results, removing the diversity term improved accuracy, macro AUROC, and macro F1 while increasing test loss. BRACS showed improved macro AUROC and macro F1 at the cost of lower accuracy and higher loss. These results should be interpreted in the context of the different checkpoint-selection experiments above.

### Attention visualization

In the report's baseline attention-map example, ABMIL correctly classified a tumor-positive slide with a predicted probability of 0.988. High-attention regions overlapped much of the annotated tumor area, although some high-attention patches appeared outside it. The attention map indicates relative patch importance for slide classification and should be interpreted accordingly.

## Conclusion

Multi-Head ABMIL was able to learn alternative slide representations and improved several metrics on C17. The improvements varied across datasets, and the original ABMIL remained a strong baseline. The experiments also showed that checkpoint selection and diversity regularization influence test performance. Further work could tune the number of heads and diversity-loss weight and investigate the proposed spatial regularization method.

## Getting started

From the repository root, install the dependencies and launch JupyterLab in the working code directory:

```bash
cd projectA/code
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

The course [starter README](code/Project_A_Starter_Code/Project_A_Starter_Code/README.md) provides the download instructions for the pre-extracted features ([Zenodo record](https://zenodo.org/records/23130543)). Place the HDF5 files under `projectA/code/feature/` in this structure:

```text
feature/
├── C16/patch_feats_pretrain_medical_ssl.h5
├── C17/patch_feats_pretrain_medical_ssl.h5
└── BRACS/patch_feats_pretrain_medical_ssl.h5
```

Open `ECE1512_ProjectA.ipynb` for the baseline or `multi-attention.ipynb` for the extension. Set `DATASET` to `C16`, `C17`, or `BRACS` in the setup cell and run the notebook in order. If you store features elsewhere, update `data_dir` in the corresponding YAML configuration. Whole-slide attention visualization also requires the associated raw slide image.

The large feature files and the full report are stored separately. The source notebooks, starter package, configuration files, and metadata are included here.
