# PMRNet: Pathway-Guided Max-Relative Network for Cancer Drug Response Prediction

This repository contains the anonymized implementation of PMRNet for binary cancer drug response prediction.

PMRNet predicts whether a cancer cell line is sensitive or resistant to a given drug by jointly modeling multi-omics cell features and drug feature vectors. The final model includes:

- Pathway-aware grouping for gene expression, mutation, and CNA features
- Controlled Max-Relative Convolution for local cell-line relation modeling
- Residual cell-drug CrossAttention fusion
- Responder-aware auxiliary contrastive supervision used only during training

The following exploratory or deprecated branches are not part of the final model and are not included in the main anonymous configuration set:

- A2 response-aware KNN
- Association graph
- EnhancedFusion
- MOLI-triplet / triplet auxiliary branch
- Adaptive module gates

## Environment

The code is based on PyTorch, MMCV, and MMClassification-style training utilities.

Recommended environment:

```bash
conda create -n pmrnet python=3.8 -y
conda activate pmrnet
pip install -r requirements/runtime.txt
pip install -r requirements.txt
```

Depending on your CUDA/PyTorch version, please install the corresponding PyTorch and MMCV versions before running experiments.

## Data

The experiments follow the MOFGCN/HCLGT-style preprocessed GDSC and CCLE protocols. Due to data redistribution restrictions, preprocessed datasets are not included in this anonymous package.

Please prepare the following directory structure:

```text
data/
  mofgcn_protocol_ccle_hclgt_exact/
    gene_feature.csv
    mutation_feature.csv
    cna_feature.csv
    drug_feature.csv
  mofgcn_protocol_ccle_hclgt_exact_splits/
    repeat0_fold0_train.csv
    repeat0_fold0_eval.csv
  mofgcn_protocol_gdsc_hclgt_exact/
    gene_feature.csv
    mutation_feature.csv
    cna_feature.csv
    drug_feature.csv
  mofgcn_protocol_gdsc_hclgt_exact_splits/
    repeat0_fold0_train.csv
    repeat0_fold0_eval.csv
  pathway_gene.csv
  gene_id_mapping.csv
```

The expected label column is `label`, where `1` denotes sensitive and `0` denotes resistant.

## Main Configurations

CCLE final model:

```text
configs/pmrnet/pmrnet_ccle_controlled_final.py
```

GDSC final model:

```text
configs/pmrnet/pmrnet_gdsc_controlled_final.py
```

## Ablation Configurations

CCLE:

```text
configs/pmrnet/ablation_ccle_pmrnet_controlled_final_wo_pathway.py
configs/pmrnet/ablation_ccle_pmrnet_controlled_final_wo_mrconv.py
configs/pmrnet/ablation_ccle_pmrnet_controlled_final_wo_responder_aux.py
configs/pmrnet/ablation_ccle_pmrnet_controlled_final_wo_cross_attention.py
```

GDSC:

```text
configs/pmrnet/ablation_gdsc_pmrnet_controlled_final_wo_pathway.py
configs/pmrnet/ablation_gdsc_pmrnet_controlled_final_wo_mrconv.py
configs/pmrnet/ablation_gdsc_pmrnet_controlled_final_wo_responder_aux.py
configs/pmrnet/ablation_gdsc_pmrnet_controlled_final_wo_cross_attention.py
```

## Training

Example: train PMRNet on CCLE with seed 0.

```bash
python tools/train.py \
  configs/pmrnet/pmrnet_ccle_controlled_final.py \
  --seed 0 \
  --cfg-options \
  runner.max_epochs=40 \
  data.samples_per_gpu=128 \
  data.val_samples_per_gpu=256 \
  data.workers_per_gpu=4 \
  evaluation.save_best=balanced_f1 \
  evaluation.metric_options.main_eval_protocol=mofgcn_balanced \
  evaluation.metric_options.threshold_policy=macro_f1_sweep \
  evaluation.metric_options.use_all_positives=True
```

Example: train PMRNet on GDSC with seed 0.

```bash
python tools/train.py \
  configs/pmrnet/pmrnet_gdsc_controlled_final.py \
  --seed 0 \
  --cfg-options \
  runner.max_epochs=40 \
  data.samples_per_gpu=128 \
  data.val_samples_per_gpu=256 \
  data.workers_per_gpu=4 \
  evaluation.save_best=balanced_f1 \
  evaluation.metric_options.main_eval_protocol=mofgcn_balanced \
  evaluation.metric_options.threshold_policy=macro_f1_sweep \
  evaluation.metric_options.use_all_positives=True
```

For five-seed experiments, repeat the command with seeds `0, 1, 2, 3, 4`.

## Evaluation

```bash
python tools/evaluate_main_table_balanced.py \
  --config configs/pmrnet/pmrnet_ccle_controlled_final.py \
  --checkpoint work_dirs/ccle_pmrnet_controlled_final_s0s4/seed0_40ep/best_balanced_f1.pth \
  --split test \
  --threshold-policy macro_f1_sweep \
  --batch-size 256 \
  --workers-per-gpu 4 \
  --device cuda \
  --overwrite
```

Replace the config and checkpoint paths for GDSC or ablation variants.

## Notes for Anonymous Review

This package intentionally excludes:

- training logs
- checkpoints
- `work_dirs` results
- local manuscript files
- raw or preprocessed datasets
- personal paths and author identifiers

The included configuration files are standalone anonymous configs and do not depend on legacy experimental branches.


