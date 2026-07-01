import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import Dataset

from mmcls.utils.omics_grouping import build_equal_groups, preprocess_omics_table

from .builder import DATASETS
from .multiomics_dataset import _read_table, _zscore


@DATASETS.register_module()
class MOFGCNProtocolDataset(Dataset):
    """MOFGCN/HCLGT protocol dataset using COSMIC cell IDs and CID drugs."""

    CLASSES = ['resistant', 'sensitive']

    def __init__(self,
                 gene_feature_file,
                 mutation_feature_file,
                 cna_feature_file,
                 drug_feature_file,
                 response_file,
                 train_response_file=None,
                 mode='train',
                 task='classification',
                 cell_col='cell_id',
                 drug_col='drug_id',
                 label_col='label',
                 pathway_file=None,
                 gene_id_map_file=None,
                 expr_fallback_groups=8,
                 meth_fallback_groups=8,
                 mut_fallback_groups=32,
                 expr_max_pathway_groups=None,
                 meth_max_pathway_groups=None,
                 mut_max_pathway_groups=None,
                 preprocess_features=True,
                 require_pathway=False,
                 grouping_type='pathway',
                 zscore_features=True,
                 eval_style='default',
                 hclgt_threshold_start=0.1,
                 hclgt_threshold_end=0.9,
                 hclgt_threshold_step=0.05,
                 split_method='predefined',
                 return_association_graph=False,
                 random_state=0):
        self.mode = mode
        self.task = task
        self.cell_col = cell_col
        self.drug_col = drug_col
        self.label_col = label_col
        self.split_method = split_method
        self.return_association_graph = return_association_graph
        self.eval_style = eval_style
        self.hclgt_threshold_start = hclgt_threshold_start
        self.hclgt_threshold_end = hclgt_threshold_end
        self.hclgt_threshold_step = hclgt_threshold_step
        self.preprocess_features = preprocess_features
        self.require_pathway = require_pathway
        if grouping_type not in ('pathway', 'equal_same_count'):
            raise ValueError(
                'grouping_type must be "pathway" or "equal_same_count", '
                f'got {grouping_type}.')
        self.grouping_type = grouping_type
        self.pathway_file = pathway_file
        self.gene_id_map_file = gene_id_map_file
        self.zscore_features = zscore_features

        expression = _read_table(gene_feature_file)
        mutation = _read_table(mutation_feature_file)
        methylation = _read_table(cna_feature_file)
        drug_features = _read_table(drug_feature_file)
        drug_features = drug_features.select_dtypes(include=[np.number])

        if preprocess_features:
            expression, self.expression_group_sizes = preprocess_omics_table(
                expression,
                omics_type='expression',
                pathway_file=pathway_file,
                gene_id_map_file=gene_id_map_file,
                fallback_groups=expr_fallback_groups,
                max_pathway_groups=expr_max_pathway_groups,
                require_pathway=require_pathway)
            methylation, self.methylation_group_sizes = preprocess_omics_table(
                methylation,
                omics_type='cna',
                pathway_file=pathway_file,
                gene_id_map_file=gene_id_map_file,
                fallback_groups=meth_fallback_groups,
                max_pathway_groups=meth_max_pathway_groups,
                require_pathway=require_pathway)
            mutation, self.mutation_group_sizes = preprocess_omics_table(
                mutation,
                omics_type='mutation',
                pathway_file=pathway_file,
                gene_id_map_file=gene_id_map_file,
                fallback_groups=mut_fallback_groups,
                max_pathway_groups=mut_max_pathway_groups,
                require_pathway=require_pathway)
            if grouping_type == 'equal_same_count':
                self.expression_group_sizes = build_equal_groups(
                    expression.shape[1], len(self.expression_group_sizes))
                self.methylation_group_sizes = build_equal_groups(
                    methylation.shape[1], len(self.methylation_group_sizes))
                self.mutation_group_sizes = build_equal_groups(
                    mutation.shape[1], len(self.mutation_group_sizes))
        else:
            self.expression_group_sizes = build_equal_groups(
                expression.shape[1], expr_fallback_groups)
            self.methylation_group_sizes = build_equal_groups(
                methylation.shape[1], meth_fallback_groups)
            self.mutation_group_sizes = build_equal_groups(
                mutation.shape[1], mut_fallback_groups)

        if isinstance(response_file, str):
            response_file = response_file.format(
                seed=random_state, mode=mode, split=mode)
        if train_response_file is None:
            train_response_file = response_file
        if isinstance(train_response_file, str):
            train_response_file = train_response_file.format(
                seed=random_state, mode='train', split='train')

        response = pd.read_csv(response_file)
        response[cell_col] = response[cell_col].astype(str)
        response[drug_col] = response[drug_col].astype(str)
        response[label_col] = response[label_col].astype(int)
        train_response = pd.read_csv(train_response_file)
        train_response[cell_col] = train_response[cell_col].astype(str)
        train_response[drug_col] = train_response[drug_col].astype(str)
        train_response[label_col] = train_response[label_col].astype(int)

        common_cells = (
            set(expression.index) & set(methylation.index) & set(mutation.index))
        common_drugs = set(drug_features.index)
        response = response[
            response[cell_col].isin(common_cells)
            & response[drug_col].isin(common_drugs)].copy()
        train_response = train_response[
            train_response[cell_col].isin(common_cells)
            & train_response[drug_col].isin(common_drugs)].copy()
        if response.empty:
            raise ValueError(
                'No MOFGCN protocol response rows match feature coverage.')
        if train_response.empty:
            raise ValueError(
                'No train response rows are available for profiles/graph.')

        train_cells = train_response[cell_col].unique()
        expression = expression.loc[sorted(common_cells)]
        methylation = methylation.loc[sorted(common_cells)]
        mutation = mutation.loc[sorted(common_cells)]
        if zscore_features:
            expression = _zscore(expression, train_cells)
            methylation = _zscore(methylation, train_cells)
            mutation = _zscore(mutation, train_cells)

        self.expression = expression
        self.methylation = methylation
        self.cna = self.methylation
        self.mutation = mutation
        self.response = response.reset_index(drop=True)
        self.cell_response_profiles, self.response_drug_to_idx = (
            self._build_train_response_profiles(train_response))
        (self.assoc_cell_to_idx, self.assoc_drug_to_idx,
         self.assoc_edge_index, self.assoc_edge_type) = (
             self._build_train_association_graph(train_response))
        self.assoc_num_cells = len(self.assoc_cell_to_idx)
        self.assoc_num_drugs = len(self.assoc_drug_to_idx)
        self.response_profile_dim = len(self.response_drug_to_idx)
        self.default_response_profile = np.zeros(
            self.response_profile_dim, dtype=np.float32)

        self.expression_dim = expression.shape[1]
        self.methylation_dim = methylation.shape[1]
        self.cna_dim = self.methylation_dim
        self.mutation_dim = mutation.shape[1]
        self.drug_dim = drug_features.shape[1]
        self.drug_node_dim = 32
        self.cna_group_sizes = self.methylation_group_sizes
        self._build_fast_index_cache(drug_features)

    def _build_train_response_profiles(self, train_response):
        drug_ids = sorted(train_response[self.drug_col].astype(str).unique())
        drug_to_idx = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
        profiles = {}
        for cell_id, group in train_response.groupby(self.cell_col):
            profile = np.zeros(len(drug_ids), dtype=np.float32)
            for _, row in group.iterrows():
                profile[drug_to_idx[str(row[self.drug_col])]] = float(
                    row[self.label_col])
            profiles[str(cell_id)] = profile
        return profiles, drug_to_idx

    def _build_train_association_graph(self, train_response):
        cell_ids = sorted(train_response[self.cell_col].astype(str).unique())
        drug_ids = sorted(train_response[self.drug_col].astype(str).unique())
        cell_to_idx = {cell_id: idx for idx, cell_id in enumerate(cell_ids)}
        drug_to_idx = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
        num_cells = len(cell_to_idx)
        src_nodes, dst_nodes, edge_types = [], [], []
        for _, row in train_response.iterrows():
            cell_idx = cell_to_idx[str(row[self.cell_col])]
            drug_idx = num_cells + drug_to_idx[str(row[self.drug_col])]
            edge_type = int(row[self.label_col])
            if edge_type not in (0, 1):
                raise ValueError(f'edge_type must be 0/1, got {edge_type}')
            src_nodes.extend([cell_idx, drug_idx])
            dst_nodes.extend([drug_idx, cell_idx])
            edge_types.extend([edge_type, edge_type])
        return (
            cell_to_idx, drug_to_idx,
            np.asarray([src_nodes, dst_nodes], dtype=np.int64),
            np.asarray(edge_types, dtype=np.int64))

    def _build_fast_index_cache(self, drug_features):
        cell_ids = list(self.expression.index.astype(str))
        drug_ids = list(drug_features.index.astype(str))
        self.cell_to_feature_idx = {cell_id: idx for idx, cell_id in enumerate(cell_ids)}
        self.drug_to_feature_idx = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
        self.expression_values = self.expression.values.astype(np.float32, copy=False)
        self.methylation_values = self.methylation.values.astype(np.float32, copy=False)
        self.mutation_values = self.mutation.values.astype(np.float32, copy=False)
        self.drug_values = drug_features.values.astype(np.float32, copy=False)

        cell_values = self.response[self.cell_col].astype(str).values
        drug_values = self.response[self.drug_col].astype(str).values
        self.sample_cell_feature_idx = np.asarray(
            [self.cell_to_feature_idx[cell_id] for cell_id in cell_values],
            dtype=np.int64)
        self.sample_drug_feature_idx = np.asarray(
            [self.drug_to_feature_idx[drug_id] for drug_id in drug_values],
            dtype=np.int64)
        self.sample_labels = self.response[self.label_col].astype(
            np.int64).values
        self.sample_assoc_cell_idx = np.asarray(
            [self.assoc_cell_to_idx.get(cell_id, -1) for cell_id in cell_values],
            dtype=np.int64)
        self.sample_assoc_drug_idx = np.asarray(
            [self.assoc_drug_to_idx.get(drug_id, -1) for drug_id in drug_values],
            dtype=np.int64)

        profile_matrix = np.zeros(
            (len(cell_ids), self.response_profile_dim), dtype=np.float32)
        for cell_id, profile in self.cell_response_profiles.items():
            feature_idx = self.cell_to_feature_idx.get(cell_id)
            if feature_idx is not None:
                profile_matrix[feature_idx] = profile
        self.response_profile_matrix = profile_matrix
        self.sample_response_drug_idx = np.asarray(
            [self.response_drug_to_idx.get(drug_id, -1) for drug_id in drug_values],
            dtype=np.int64)
        self.assoc_edge_index_tensor = torch.from_numpy(self.assoc_edge_index)
        self.assoc_edge_type_tensor = torch.from_numpy(self.assoc_edge_type)

    def __len__(self):
        return len(self.response)

    def __getitem__(self, idx):
        cell_feature_idx = self.sample_cell_feature_idx[idx]
        drug_feature_idx = self.sample_drug_feature_idx[idx]
        item = {
            'expression': torch.from_numpy(
                self.expression_values[cell_feature_idx]),
            'methylation': torch.from_numpy(
                self.methylation_values[cell_feature_idx]),
            'mutation': torch.from_numpy(
                self.mutation_values[cell_feature_idx]),
            'drug': torch.from_numpy(self.drug_values[drug_feature_idx]),
            'gt_label': torch.tensor(self.sample_labels[idx], dtype=torch.long),
        }
        response_profile = self.response_profile_matrix[cell_feature_idx].copy()
        drug_idx = self.sample_response_drug_idx[idx]
        if drug_idx >= 0:
            response_profile[drug_idx] = 0.0
        item['response_profile'] = torch.tensor(
            response_profile, dtype=torch.float32)
        if self.return_association_graph:
            item.update({
                'cell_idx': torch.tensor(
                    self.sample_assoc_cell_idx[idx], dtype=torch.long),
                'assoc_drug_idx': torch.tensor(
                    self.sample_assoc_drug_idx[idx], dtype=torch.long),
            })
        return item

    def collate_fn(self, batch):
        data = {
            key: torch.stack([sample[key] for sample in batch], dim=0)
            for key in (
                'expression', 'methylation', 'mutation', 'drug', 'gt_label',
                'response_profile')
        }
        if self.return_association_graph:
            data['cell_idx'] = torch.stack(
                [sample['cell_idx'] for sample in batch], dim=0)
            data['assoc_drug_idx'] = torch.stack(
                [sample['assoc_drug_idx'] for sample in batch], dim=0)
            data['assoc_edge_index'] = self.assoc_edge_index_tensor
            data['assoc_edge_type'] = self.assoc_edge_type_tensor
        return data

    def evaluate(self,
                 results,
                 metric='auto',
                 metric_options=None,
                 logger=None,
                 **kwargs):
        metric_options = metric_options or {}
        include_diagnostics = metric_options.get(
            'include_diagnostics', kwargs.get('include_diagnostics', False))
        main_eval_protocol = metric_options.get(
            'main_eval_protocol', kwargs.get('main_eval_protocol', 'default'))
        threshold_policy = metric_options.get(
            'threshold_policy', kwargs.get('threshold_policy', 'hclgt_sweep'))

        def main_metrics(eval_results):
            keys = ('auc', 'accuracy', 'precision', 'f1')
            return {
                key: eval_results[key]
                for key in keys if key in eval_results
            }

        def threshold_values():
            return np.arange(
                self.hclgt_threshold_start,
                self.hclgt_threshold_end,
                self.hclgt_threshold_step)

        def select_threshold(labels, scores):
            if threshold_policy == 'fixed':
                return float(metric_options.get(
                    'threshold', kwargs.get('threshold', 0.5)))
            best_threshold = 0.5
            best_f1 = 0.0
            for threshold in threshold_values():
                threshold_pred = (scores >= threshold).astype(np.int32)
                current_f1 = f1_score(
                    labels,
                    threshold_pred,
                    average='macro',
                    zero_division=0)
                if current_f1 > best_f1:
                    best_f1 = float(current_f1)
                    best_threshold = float(threshold)
            return best_threshold

        def binary_metrics(labels, scores, threshold):
            pred_labels = (scores >= threshold).astype(np.int32)
            eval_results = {
                'accuracy': accuracy_score(labels, pred_labels),
                'f1': f1_score(
                    labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'precision': precision_score(
                    labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'f1_macro': f1_score(
                    labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'precision_macro': precision_score(
                    labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'f1_sensitive': f1_score(
                    labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'precision_sensitive': precision_score(
                    labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'recall_sensitive': recall_score(
                    labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'pred_sensitive_rate': float(pred_labels.mean()),
                'true_sensitive_rate': float(labels.mean()),
                'best_threshold': float(threshold),
            }
            if len(np.unique(labels)) == 2:
                eval_results['auc'] = roc_auc_score(labels, scores)
                eval_results['aupr'] = average_precision_score(labels, scores)
            return eval_results

        def observed_eval_mask():
            if 'observed' in self.response.columns:
                return self.response['observed'].astype(bool).values
            if 'missing' in self.response.columns:
                return ~self.response['missing'].astype(bool).values
            return np.ones(len(self.response), dtype=bool)

        def balanced_indices(labels):
            observed = observed_eval_mask()
            pos_idx = np.where(observed & (labels == 1))[0]
            neg_idx = np.where(observed & (labels == 0))[0]
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                raise ValueError(
                    'MOFGCN balanced eval needs observed positive and '
                    'negative rows.')
            use_all_pos = metric_options.get(
                'use_all_positives',
                kwargs.get('use_all_positives', True))
            selected_pos = pos_idx.copy()
            if not use_all_pos:
                fold = int(metric_options.get('fold', kwargs.get('fold', 0)))
                repeat = int(metric_options.get(
                    'repeat', kwargs.get('repeat', 0)))
                num_folds = int(metric_options.get(
                    'num_folds', kwargs.get('num_folds', 5)))
                rng_pos = np.random.RandomState(
                    int(metric_options.get('seed', kwargs.get('seed', 0))))
                for _ in range(repeat + 1):
                    rng_pos.shuffle(selected_pos)
                selected_pos = np.array_split(selected_pos, num_folds)[fold]
            if len(neg_idx) < len(selected_pos):
                raise ValueError(
                    'Not enough observed negatives for balanced eval: '
                    f'positives={len(selected_pos)}, negatives={len(neg_idx)}')
            seed = int(metric_options.get('seed', kwargs.get('seed', 0)))
            repeat = int(metric_options.get('repeat', kwargs.get('repeat', 0)))
            fold = int(metric_options.get('fold', kwargs.get('fold', 0)))
            rng_neg = np.random.RandomState(
                seed + 1000003 * repeat + 9176 * fold + 17)
            selected_neg = rng_neg.choice(
                neg_idx, size=len(selected_pos), replace=False)
            return np.concatenate([selected_pos, selected_neg])

        gt_labels = self.response[self.label_col].values
        pred = np.asarray(results)
        pred_scores = np.stack([1.0 - pred, pred], axis=1) if pred.ndim == 1 else pred
        pred_labels = np.argmax(pred_scores, axis=1)
        if main_eval_protocol == 'mofgcn_balanced':
            prob = pred_scores[:, 1]
            indices = balanced_indices(gt_labels.astype(int))
            labels = gt_labels[indices].astype(int)
            scores = prob[indices]
            best_threshold = select_threshold(labels, scores)
            eval_results = binary_metrics(labels, scores, best_threshold)
            eval_results.update({
                'balanced_auc': eval_results.get('auc', np.nan),
                'balanced_accuracy': eval_results['accuracy'],
                'balanced_precision': eval_results['precision'],
                'balanced_f1': eval_results['f1'],
            })
            if include_diagnostics:
                return eval_results
            main_eval_results = main_metrics(eval_results)
            main_eval_results.update({
                'balanced_auc': eval_results['balanced_auc'],
                'balanced_accuracy': eval_results['balanced_accuracy'],
                'balanced_precision': eval_results['balanced_precision'],
                'balanced_f1': eval_results['balanced_f1'],
            })
            return main_eval_results
        if self.eval_style == 'hclgt':
            prob = pred_scores[:, 1]
            best_threshold = select_threshold(gt_labels, prob)
            pred_labels = (prob >= best_threshold).astype(np.int32)
            eval_results = {
                'accuracy': accuracy_score(gt_labels, pred_labels),
                'f1': f1_score(
                    gt_labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'precision': precision_score(
                    gt_labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'f1_macro': f1_score(
                    gt_labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'precision_macro': precision_score(
                    gt_labels,
                    pred_labels,
                    average='macro',
                    zero_division=0),
                'f1_weighted': f1_score(
                    gt_labels,
                    pred_labels,
                    average='weighted',
                    zero_division=0),
                'precision_weighted': precision_score(
                    gt_labels,
                    pred_labels,
                    average='weighted',
                    zero_division=0),
                'f1_sensitive': f1_score(
                    gt_labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'precision_sensitive': precision_score(
                    gt_labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'recall_sensitive': recall_score(
                    gt_labels,
                    pred_labels,
                    pos_label=1,
                    zero_division=0),
                'f1_resistant': f1_score(
                    gt_labels,
                    pred_labels,
                    pos_label=0,
                    zero_division=0),
                'precision_resistant': precision_score(
                    gt_labels,
                    pred_labels,
                    pos_label=0,
                    zero_division=0),
                'recall_resistant': recall_score(
                    gt_labels,
                    pred_labels,
                    pos_label=0,
                    zero_division=0),
                'pred_sensitive_rate': float(pred_labels.mean()),
                'true_sensitive_rate': float(gt_labels.mean()),
                'best_threshold': best_threshold,
            }
            if pred_scores.shape[1] == 2 and len(np.unique(gt_labels)) == 2:
                eval_results['auc'] = roc_auc_score(gt_labels, prob)
                eval_results['aupr'] = average_precision_score(gt_labels, prob)
            return eval_results if include_diagnostics else main_metrics(
                eval_results)
        eval_results = {
            'accuracy': accuracy_score(gt_labels, pred_labels),
            'f1': f1_score(gt_labels, pred_labels, zero_division=0),
            'mcc': matthews_corrcoef(gt_labels, pred_labels),
            'precision': precision_score(gt_labels, pred_labels,
                                         zero_division=0),
            'recall': recall_score(gt_labels, pred_labels, zero_division=0),
            'f1_macro': f1_score(
                gt_labels, pred_labels, average='macro', zero_division=0),
            'precision_macro': precision_score(
                gt_labels, pred_labels, average='macro', zero_division=0),
            'f1_weighted': f1_score(
                gt_labels, pred_labels, average='weighted', zero_division=0),
            'precision_weighted': precision_score(
                gt_labels, pred_labels, average='weighted', zero_division=0),
            'f1_sensitive': f1_score(
                gt_labels, pred_labels, pos_label=1, zero_division=0),
            'precision_sensitive': precision_score(
                gt_labels, pred_labels, pos_label=1, zero_division=0),
            'recall_sensitive': recall_score(
                gt_labels, pred_labels, pos_label=1, zero_division=0),
            'f1_resistant': f1_score(
                gt_labels, pred_labels, pos_label=0, zero_division=0),
            'precision_resistant': precision_score(
                gt_labels, pred_labels, pos_label=0, zero_division=0),
            'recall_resistant': recall_score(
                gt_labels, pred_labels, pos_label=0, zero_division=0),
            'pred_sensitive_rate': float(pred_labels.mean()),
            'true_sensitive_rate': float(gt_labels.mean()),
        }
        if pred_scores.shape[1] == 2 and len(np.unique(gt_labels)) == 2:
            eval_results['auc'] = roc_auc_score(gt_labels, pred_scores[:, 1])
            eval_results['aupr'] = average_precision_score(
                gt_labels, pred_scores[:, 1])
        return eval_results if include_diagnostics else main_metrics(
            eval_results)
