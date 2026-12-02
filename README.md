# SAFIB

The official source code for **SAFIB: Spectral Adaptive Fusion with Information Bottleneck for Incomplete Multimodal Recommendation**.

## Overview

SAFIB is a multimodal recommendation framework designed for missing modality scenarios. It decomposes user and item representations into spectral bands, applies adaptive task-aware frequency fusion, and uses an information bottleneck objective to learn robust representations. The implementation also supports spectral band masking as a consistency regularizer for missing-modality robustness.

SAFIB uses a stabilized SVD backward pass for spectral band reconstruction, clips the total gradient norm to 5, and stops with a diagnostic if it encounters non-finite values. The SVD forward pass, coupled IB regularizer, cross-modality alignment, and spectral band masking are preserved.

## Environment

Use Python 3.10. For GPU training, install the PyTorch and torchvision builds that match your CUDA setup before installing the remaining dependencies. The verified versions are listed in `environment.json`.

    python -m pip install -r requirements.txt

## Dataset

Download Baby/Sports/Clothing data in the MMRec format and place each dataset under `data/[dataset]/`. Each dataset directory should contain its tab-separated interaction file (for example, `baby.inter`) and the feature files `image_feat.npy` and `text_feat.npy`. The interaction file must contain the existing train, validation, and test labels in the `x_label` column. Reference input checksums are listed in `data_manifest.json`. Regenerated mask files can have different checksums if NumPy serializes the same item IDs with a different integer dtype.

## Missing Modality Setting

Generate the fixed missing-item mask from the interaction file:

    cd data
    python preprocess_missing_modality.py --dataset baby --missing_ratio 0.666 --seed 1225
    cd ..

This writes `data/baby/missing_items_0.666.npy`. Use the same commands with `sports` or `clothing` for the other datasets.

## Training and Evaluation

From the repository root, check the inputs and then start training:

    python run.py --dataset baby --check_data
    python run.py --dataset baby --gpu_id 0

By default, training uses seed 999 and selects the epoch by validation Recall@20. The run directory under `runs/` contains the configuration, logs, numerical diagnostics, and test metrics at the selected epoch in `result.json`. Use `--cpu` for CPU training or `--user_cold_start 1` for evaluation on users with at most five training interactions.

The original entry point is also available:

    cd src
    python main.py --model SAFIB --dataset baby --gpu_id 0

## Stability Tests

From the repository root:

    python -m unittest discover -s tests -p "test_*.py"

The tests cover gradient correctness, repeated and zero singular values, non-finite values, and a short CPU training run on synthetic data.

## Configuration

Model hyperparameters are stored in:

    src/configs/model/SAFIB.yaml

Dataset-specific settings are stored in:

    src/configs/dataset/

General training and evaluation settings are stored in:

    src/configs/overall.yaml

Run `python run.py --help` to list runtime options.

## Repository Structure

    SAFIB/
    |-- data/
    |   `-- preprocess_missing_modality.py
    |-- src/
    |   |-- common/
    |   |-- configs/
    |   |-- models/
    |   |-- utils/
    |   `-- main.py
    |-- tests/
    |-- run.py
    |-- README.md
    `-- requirements.txt

## Citation

If you use SAFIB in your research, please cite our AAAI-27 paper.

```bibtex
@inproceedings{zhang2027safib,
  title = {{SAFIB}: Spectral Adaptive Fusion with Information Bottleneck for Incomplete Multimodal Recommendation},
  author = {Zhang, Lei and Zhu, Sangqi and Zhang, Jianxin and Ge, Yuanyuan and
            Yang, Haipeng and Sun, Fubo and Zhao, Hongke and Wu, Likang},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year = {2027}
}
```
