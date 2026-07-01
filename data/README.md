# Data Directory

Preprocessed GDSC and CCLE files are not included in this anonymous repository.

Please place the MOFGCN/HCLGT-style preprocessed files under this directory before training or evaluation.

Expected structure:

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

The response split files should contain at least:

```text
cell_id, drug_id, label
```

where `label=1` denotes sensitive and `label=0` denotes resistant.

