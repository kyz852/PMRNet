# Standalone anonymous PMRNet config. Generated from the project final config; no legacy _base_ dependency is required.

checkpoint_config = dict(interval=1)
log_config = dict(interval=20, hooks=[dict(type='TextLoggerHook')])
dist_params = dict(backend='gloo')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
dataset_type = 'MOFGCNProtocolDataset'
work_dir = './work_dirs/ccle_pmrnet_controlled_final_ablation_s0s4/wo_pathway'
model = dict(
    type='OmicsDrugResponseModel',
    expression_dim=1,
    methylation_dim=1,
    mutation_dim=1,
    drug_dim=1,
    expr_groups=8,
    meth_groups=8,
    mut_groups=32,
    k=5,
    omics_hidden_dim=128,
    omics_out_dim=128,
    drug_hidden_dim=128,
    drug_out_dim=128,
    drug_encoder_type='gcn',
    drug_node_dim=32,
    drug_gcn_layers=3,
    fusion_hidden_dim=128,
    fusion_type='residual_cross_attention',
    num_classes=2,
    task='classification',
    use_response_aware_knn=False,
    response_knn_alpha=0.7,
    response_knn_beta=0.3,
    use_association_graph=False,
    assoc_hidden_dim=128,
    assoc_num_layers=1,
    assoc_dropout=0.1,
    assoc_fusion_type='concat',
    assoc_mask_current_edges=True,
    use_dual_relation_head=False,
    relation_scorer_type='mlp',
    use_learnable_relation_gate=True,
    relation_logit_init=0.1,
    relation_logit_weight=0.3,
    use_matrix_recon_loss=False,
    matrix_recon_loss_weight=0.1,
    matrix_recon_num_pos=256,
    matrix_recon_num_neg=256,
    matrix_recon_sampler='balanced',
    use_enhanced_drug_encoder=False,
    use_enhanced_fusion=False,
    fusion_dropout=0.1,
    dropout=0.1,
    use_response_contrastive_loss=True,
    contrastive_loss_weight=0.005,
    contrastive_temperature=0.2,
    contrastive_dim=128,
    contrastive_use_drug=True,
    contrastive_drug_fallback=True,
    contrastive_pos_anchor_weight=2.0,
    contrastive_neg_anchor_weight=0.25,
    use_response_triplet_loss=False,
    triplet_loss_weight=0.0,
    triplet_margin=0.3,
    triplet_use_drug=True,
    triplet_drug_fallback=True,
    triplet_pos_anchor_only=True,
    use_max_relative_conv=True,
    use_explicit_mr_residual=True,
    mr_scale=0.1,
    cross_attn_residual_scale=0.05,
    use_moli_triplet=False,
    moli_triplet_weight=0.0,
    use_adaptive_module_gates=False,
    print_module_gates=False)
common_dataset = dict(
    type='MOFGCNProtocolDataset',
    gene_feature_file='data/mofgcn_protocol_ccle_hclgt_exact/gene_feature.csv',
    mutation_feature_file=
    'data/mofgcn_protocol_ccle_hclgt_exact/mutation_feature.csv',
    cna_feature_file='data/mofgcn_protocol_ccle_hclgt_exact/cna_feature.csv',
    drug_feature_file='data/mofgcn_protocol_ccle_hclgt_exact/drug_feature.csv',
    train_response_file=
    'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_train.csv',
    cell_col='cell_id',
    drug_col='drug_id',
    label_col='label',
    split_method='predefined',
    return_association_graph=True,
    preprocess_features=True,
    zscore_features=False,
    eval_style='hclgt',
    expr_fallback_groups=8,
    meth_fallback_groups=8,
    mut_fallback_groups=32,
    task='classification',
    require_pathway=True,
    pathway_file='data/pathway_gene.csv',
    gene_id_map_file='data/gene_id_mapping.csv',
    expr_max_pathway_groups=16,
    meth_max_pathway_groups=16,
    mut_max_pathway_groups=32)
data = dict(
    samples_per_gpu=128,
    workers_per_gpu=4,
    val_samples_per_gpu=256,
    pin_memory=True,
    persistent_workers=True,
    sampler=dict(type='WeightedClassSampler', replacement=True),
    train=dict(
        type='MOFGCNProtocolDataset',
        gene_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/gene_feature.csv',
        mutation_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/mutation_feature.csv',
        cna_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/cna_feature.csv',
        drug_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/drug_feature.csv',
        train_response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_train.csv',
        cell_col='cell_id',
        drug_col='drug_id',
        label_col='label',
        split_method='predefined',
        return_association_graph=True,
        preprocess_features=True,
        zscore_features=False,
        eval_style='hclgt',
        expr_fallback_groups=8,
        meth_fallback_groups=8,
        mut_fallback_groups=32,
        task='classification',
        response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_train.csv',
        mode='train',
        require_pathway=True,
        pathway_file='data/pathway_gene.csv',
        gene_id_map_file='data/gene_id_mapping.csv',
        expr_max_pathway_groups=16,
        meth_max_pathway_groups=16,
        mut_max_pathway_groups=32,
        grouping_type='equal_same_count'),
    val=dict(
        type='MOFGCNProtocolDataset',
        gene_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/gene_feature.csv',
        mutation_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/mutation_feature.csv',
        cna_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/cna_feature.csv',
        drug_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/drug_feature.csv',
        train_response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_train.csv',
        cell_col='cell_id',
        drug_col='drug_id',
        label_col='label',
        split_method='predefined',
        return_association_graph=True,
        preprocess_features=True,
        zscore_features=False,
        eval_style='hclgt',
        expr_fallback_groups=8,
        meth_fallback_groups=8,
        mut_fallback_groups=32,
        task='classification',
        response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_eval.csv',
        mode='val',
        require_pathway=True,
        pathway_file='data/pathway_gene.csv',
        gene_id_map_file='data/gene_id_mapping.csv',
        expr_max_pathway_groups=16,
        meth_max_pathway_groups=16,
        mut_max_pathway_groups=32,
        grouping_type='equal_same_count'),
    test=dict(
        type='MOFGCNProtocolDataset',
        gene_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/gene_feature.csv',
        mutation_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/mutation_feature.csv',
        cna_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/cna_feature.csv',
        drug_feature_file=
        'data/mofgcn_protocol_ccle_hclgt_exact/drug_feature.csv',
        response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_eval.csv',
        train_response_file=
        'data/mofgcn_protocol_ccle_hclgt_exact_splits/repeat0_fold0_train.csv',
        cell_col='cell_id',
        drug_col='drug_id',
        label_col='label',
        split_method='predefined',
        return_association_graph=True,
        preprocess_features=True,
        require_pathway=True,
        zscore_features=False,
        pathway_file='data/pathway_gene.csv',
        gene_id_map_file='data/gene_id_mapping.csv',
        eval_style='hclgt',
        expr_fallback_groups=8,
        meth_fallback_groups=8,
        mut_fallback_groups=32,
        expr_max_pathway_groups=16,
        meth_max_pathway_groups=16,
        mut_max_pathway_groups=32,
        task='classification',
        mode='test',
        grouping_type='equal_same_count'))
evaluation = dict(
    interval=1,
    metric=['auc', 'accuracy', 'precision', 'f1'],
    save_best='balanced_f1',
    metric_options=dict(
        main_eval_protocol='mofgcn_balanced',
        threshold_policy='macro_f1_sweep',
        use_all_positives=True))
optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.0001)
optimizer_config = dict(grad_clip=dict(max_norm=5.0))
fp16 = dict(loss_scale='dynamic')
lr_config = dict(policy='CosineAnnealing', min_lr=1e-06)
runner = dict(type='EpochBasedRunner', max_epochs=40)
