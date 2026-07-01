import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, average_precision_score,
                             matthews_corrcoef)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from mmcls.utils.omics_grouping import preprocess_omics_table

from .builder import DATASETS

ATOM_TYPES = [
    'C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B', 'Si', 'Se',
    'Na', 'K', 'Ca', 'Other'
]
ATOM_FEATURE_DIM = 32


def _read_table(path):
    table = pd.read_csv(path, index_col=0)
    table.index = table.index.astype(str)
    return table.fillna(0)


def _zscore(table, train_index):
    train_values = table.loc[train_index].values.astype(np.float32)
    mean = train_values.mean(axis=0, keepdims=True)
    std = train_values.std(axis=0, keepdims=True) + 1e-8
    values = (table.values.astype(np.float32) - mean) / std
    return pd.DataFrame(values, index=table.index, columns=table.columns)


def _hashed_smiles(smiles, dim):
    bits = np.zeros(dim, dtype=np.float32)
    for i, ch in enumerate(str(smiles)):
        digest = hashlib.md5(f'{i}:{ch}'.encode('utf-8')).hexdigest()
        bits[int(digest, 16) % dim] = 1.0
    return bits


def _one_hot(value, choices):
    vec = np.zeros(len(choices), dtype=np.float32)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices) - 1
    vec[idx] = 1.0
    return vec


def _pad_features(features):
    out = np.zeros(ATOM_FEATURE_DIM, dtype=np.float32)
    n = min(len(features), ATOM_FEATURE_DIM)
    out[:n] = features[:n]
    return out


def _normalize_adj(adj):
    degree = adj.sum(axis=1, keepdims=True)
    degree[degree == 0] = 1.0
    return adj / degree


def _smiles_graph_with_rdkit(smiles, max_nodes):
    try:
        from rdkit import Chem
    except ImportError:
        return None

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    atoms = list(mol.GetAtoms())[:max_nodes]
    nodes = np.zeros((max_nodes, ATOM_FEATURE_DIM), dtype=np.float32)
    adj = np.eye(max_nodes, dtype=np.float32)
    for i, atom in enumerate(atoms):
        symbol = atom.GetSymbol()
        features = np.concatenate([
            _one_hot(symbol, ATOM_TYPES),
            _one_hot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5]),
            np.array([
                float(atom.GetIsAromatic()),
                float(atom.GetFormalCharge()),
                float(atom.GetTotalNumHs()),
                float(atom.GetMass() / 200.0),
            ], dtype=np.float32)
        ])
        nodes[i] = _pad_features(features)

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin < max_nodes and end < max_nodes:
            adj[begin, end] = 1.0
            adj[end, begin] = 1.0
    return nodes, _normalize_adj(adj)


def _smiles_graph_fallback(smiles, max_nodes):
    tokens = list(str(smiles))[:max_nodes]
    nodes = np.zeros((max_nodes, ATOM_FEATURE_DIM), dtype=np.float32)
    adj = np.eye(max_nodes, dtype=np.float32)
    vocab = list('CNOSFPclBrI[]=#()123456789+-/@\\')
    for i, token in enumerate(tokens):
        features = _one_hot(token, vocab + ['Other'])
        nodes[i] = _pad_features(features)
        if i > 0:
            adj[i, i - 1] = 1.0
            adj[i - 1, i] = 1.0
    return nodes, _normalize_adj(adj)


def _smiles_to_graph(smiles, max_nodes):
    graph = _smiles_graph_with_rdkit(smiles, max_nodes)
    if graph is not None:
        return graph
    return _smiles_graph_fallback(smiles, max_nodes)


@DATASETS.register_module()
class MultiOmicsDataset(Dataset):
    """Cell-line drug response dataset for three omics modalities.

    Expected response CSV columns:
        cell_line, drug_id, label

    Optional drug files:
        drug_feature_file: rows indexed by drug_id, numeric drug features.
        smiles_file: rows indexed by drug_id with a SMILES column. If RDKit is
        not used yet, this dataset builds a deterministic hashed SMILES vector.
    """

    CLASSES = ['resistant', 'sensitive']

    def __init__(self,
                 expression_file,
                 methylation_file,
                 mutation_file,
                 response_file=None,
                 split_file=None,
                 train_response_file=None,
                 drug_feature_file=None,
                 smiles_file=None,
                 drug_info_file=None,
                 mode='train',
                 task='classification',
                 cell_line_col='cell_line',
                 drug_col='drug_id',
                 label_col='label',
                 response_col=None,
                 threshold_col=None,
                 threshold_file=None,
                 threshold_drug_col='DrugID',
                 threshold_value_col='IC50',
                 fixed_threshold=0.0,
                 binarize_method='threshold',
                 sensitive_direction='lower',
                 split_method='response_mask',
                 smiles_col='smiles',
                 pathway_file=None,
                 return_association_graph=False,
                 expr_fallback_groups=8,
                 meth_fallback_groups=8,
                 mut_fallback_groups=32,
                 expr_max_pathway_groups=None,
                 meth_max_pathway_groups=None,
                 mut_max_pathway_groups=None,
                 max_drug_nodes=128,
                 test_size=0.2,
                 val_size=0.2,
                 random_state=0,
                 drug_feature_dim=2048):
        if response_file is None:
            response_file = split_file
        if response_file is None:
            raise ValueError(
                'MultiOmicsDataset now needs response_file. It should contain '
            'cell_line, drug_id and label/ic50 columns for drug response '
            'prediction.')

        self.mode = mode
        self.task = task
        self.cell_line_col = cell_line_col
        self.drug_col = drug_col
        self.label_col = label_col
        self.split_method = split_method
        self.return_association_graph = return_association_graph

        expression = _read_table(expression_file)
        methylation = _read_table(methylation_file)
        mutation = _read_table(mutation_file)
        expression, self.expression_group_sizes = preprocess_omics_table(
            expression,
            omics_type='expression',
            pathway_file=pathway_file,
            fallback_groups=expr_fallback_groups,
            max_pathway_groups=expr_max_pathway_groups)
        methylation, self.methylation_group_sizes = preprocess_omics_table(
            methylation,
            omics_type='methylation',
            pathway_file=pathway_file,
            fallback_groups=meth_fallback_groups,
            max_pathway_groups=meth_max_pathway_groups)
        mutation, self.mutation_group_sizes = preprocess_omics_table(
            mutation,
            omics_type='mutation',
            pathway_file=pathway_file,
            fallback_groups=mut_fallback_groups,
            max_pathway_groups=mut_max_pathway_groups)

        common_cells = (
            set(expression.index) & set(methylation.index) & set(mutation.index)
        )
        if not common_cells:
            raise ValueError('No shared cell lines across the three omics files.')

        if isinstance(response_file, str):
            response_file = response_file.format(
                seed=random_state, mode=mode, split=mode)
        if train_response_file is None and split_method == 'predefined':
            train_response_file = response_file
        if isinstance(train_response_file, str):
            train_response_file = train_response_file.format(
                seed=random_state, mode='train', split='train')
        response = pd.read_csv(response_file)
        response[cell_line_col] = response[cell_line_col].astype(str)
        response[drug_col] = response[drug_col].astype(str)
        response = response[response[cell_line_col].isin(common_cells)].copy()
        if threshold_file is not None:
            response = self._merge_thresholds(
                response=response,
                threshold_file=threshold_file,
                threshold_drug_col=threshold_drug_col,
                threshold_value_col=threshold_value_col,
                drug_col=drug_col,
                threshold_col=threshold_col or threshold_value_col)
            threshold_col = threshold_col or threshold_value_col
        response = self._prepare_response_labels(
            response=response,
            label_col=label_col,
            response_col=response_col,
            threshold_col=threshold_col,
            fixed_threshold=fixed_threshold,
            binarize_method=binarize_method,
            sensitive_direction=sensitive_direction)
        response = response.dropna(subset=[cell_line_col, drug_col, label_col])
        response = response.reset_index(drop=True)
        if response.empty:
            raise ValueError('No response rows match the shared omics cell lines.')

        train_ids, val_ids, test_ids = self._build_split_ids(
            response=response,
            split_method=split_method,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state)

        split_ids = dict(train=train_ids, val=val_ids, test=test_ids)
        if mode not in split_ids:
            raise ValueError(f'Unsupported mode: {mode}')

        if split_method == 'predefined':
            train_response = pd.read_csv(train_response_file)
            train_response[cell_line_col] = train_response[
                cell_line_col].astype(str)
            train_response[drug_col] = train_response[drug_col].astype(str)
            train_response = train_response[
                train_response[cell_line_col].isin(common_cells)]
            train_cells = train_response[cell_line_col].unique()
        else:
            train_response = response.iloc[train_ids].copy()
            train_cells = response.iloc[train_ids][cell_line_col].unique()
        expression = _zscore(expression.loc[sorted(common_cells)], train_cells)
        methylation = _zscore(methylation.loc[sorted(common_cells)], train_cells)
        mutation = _zscore(mutation.loc[sorted(common_cells)], train_cells)

        self.expression = expression
        self.methylation = methylation
        self.mutation = mutation
        self.response = response.iloc[split_ids[mode]].reset_index(drop=True)
        self.cell_response_profiles, self.response_drug_to_idx = (
            self._build_train_response_profiles(
                train_response=train_response,
                cell_line_col=cell_line_col,
                drug_col=drug_col,
                label_col=label_col))
        (self.assoc_cell_to_idx, self.assoc_drug_to_idx,
         self.assoc_edge_index, self.assoc_edge_type) = (
             self._build_train_association_graph(
                 train_response=train_response,
                 cell_line_col=cell_line_col,
                 drug_col=drug_col,
                 label_col=label_col))
        self.assoc_num_cells = len(self.assoc_cell_to_idx)
        self.assoc_num_drugs = len(self.assoc_drug_to_idx)
        self.response_profile_dim = len(self.response_drug_to_idx)
        self.default_response_profile = np.zeros(
            self.response_profile_dim, dtype=np.float32)
        missing_profile_cells = sorted(
            set(self.response[cell_line_col].astype(str)) -
            set(self.cell_response_profiles.keys()))
        if missing_profile_cells:
            print(
                f'Warning: {len(missing_profile_cells)} {mode} cell lines '
                'are absent from the train response matrix; using zero '
                f'response_profile. Examples: {missing_profile_cells[:5]}')
        missing_graph_cells = sorted(
            set(self.response[cell_line_col].astype(str)) -
            set(self.assoc_cell_to_idx.keys()))
        missing_graph_drugs = sorted(
            set(self.response[drug_col].astype(str)) -
            set(self.assoc_drug_to_idx.keys()))
        if missing_graph_cells or missing_graph_drugs:
            print(
                f'Warning: {mode} has {len(missing_graph_cells)} cells and '
                f'{len(missing_graph_drugs)} drugs absent from the train '
                'association graph; using zero association embeddings. '
                f'Cell examples: {missing_graph_cells[:5]}, '
                f'drug examples: {missing_graph_drugs[:5]}')
        self.drug_features = self._load_drug_features(
            response=response,
            drug_feature_file=drug_feature_file,
            smiles_file=smiles_file,
            drug_info_file=drug_info_file,
            smiles_col=smiles_col,
            drug_feature_dim=drug_feature_dim)
        self.drug_graphs = self._load_drug_graphs(
            response=response,
            smiles_file=smiles_file,
            smiles_col=smiles_col,
            max_drug_nodes=max_drug_nodes)

        self.expression_dim = expression.shape[1]
        self.methylation_dim = methylation.shape[1]
        self.mutation_dim = mutation.shape[1]
        self.drug_dim = len(next(iter(self.drug_features.values())))
        self.drug_node_dim = ATOM_FEATURE_DIM
        if self.task == 'classification':
            self.sample_labels = self.response[self.label_col].astype(
                np.int64).values

    def _build_train_response_profiles(self, train_response, cell_line_col,
                                       drug_col, label_col):
        if label_col not in train_response.columns:
            raise ValueError(
                f'train response file must contain `{label_col}` to build '
                'train-only response profiles.')
        train_response = train_response.dropna(
            subset=[cell_line_col, drug_col, label_col]).copy()
        train_response[cell_line_col] = train_response[cell_line_col].astype(str)
        train_response[drug_col] = train_response[drug_col].astype(str)
        train_response[label_col] = train_response[label_col].astype(float)

        drug_ids = sorted(train_response[drug_col].unique())
        drug_to_idx = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
        profiles = {}
        for cell_line, group in train_response.groupby(cell_line_col):
            profile = np.zeros(len(drug_ids), dtype=np.float32)
            for _, row in group.iterrows():
                profile[drug_to_idx[str(row[drug_col])]] = float(
                    row[label_col])
            profiles[str(cell_line)] = profile
        return profiles, drug_to_idx

    def _build_train_association_graph(self, train_response, cell_line_col,
                                       drug_col, label_col):
        if label_col not in train_response.columns:
            raise ValueError(
                f'train response file must contain `{label_col}` to build '
                'the train-only association graph.')
        train_response = train_response.dropna(
            subset=[cell_line_col, drug_col, label_col]).copy()
        train_response[cell_line_col] = train_response[cell_line_col].astype(str)
        train_response[drug_col] = train_response[drug_col].astype(str)
        train_response[label_col] = train_response[label_col].astype(int)

        cell_ids = sorted(train_response[cell_line_col].unique())
        drug_ids = sorted(train_response[drug_col].unique())
        cell_to_idx = {cell_id: idx for idx, cell_id in enumerate(cell_ids)}
        drug_to_idx = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
        num_cells = len(cell_to_idx)

        src_nodes = []
        dst_nodes = []
        edge_types = []
        for _, row in train_response.iterrows():
            cell_idx = cell_to_idx[str(row[cell_line_col])]
            drug_idx = num_cells + drug_to_idx[str(row[drug_col])]
            edge_type = int(row[label_col])
            if edge_type not in (0, 1):
                raise ValueError(
                    'association graph edge_type must be 0 or 1, '
                    f'but got {edge_type}.')
            src_nodes.extend([cell_idx, drug_idx])
            dst_nodes.extend([drug_idx, cell_idx])
            edge_types.extend([edge_type, edge_type])

        edge_index = np.asarray([src_nodes, dst_nodes], dtype=np.int64)
        edge_type = np.asarray(edge_types, dtype=np.int64)
        return cell_to_idx, drug_to_idx, edge_index, edge_type

    def _build_split_ids(self, response, split_method, test_size, val_size,
                         random_state):
        row_ids = np.arange(len(response))
        if split_method == 'predefined':
            return row_ids, row_ids, row_ids
        holdout_size = test_size + val_size
        if holdout_size <= 0 or holdout_size >= 1:
            raise ValueError('test_size + val_size must be in (0, 1).')

        if split_method in ('random', 'response_mask'):
            train_ids, temp_ids = train_test_split(
                row_ids, test_size=holdout_size, random_state=random_state)
            relative_test_size = test_size / holdout_size
            val_ids, test_ids = train_test_split(
                temp_ids,
                test_size=relative_test_size,
                random_state=random_state)
            return train_ids, val_ids, test_ids

        raise ValueError(f'Unsupported split_method: {split_method}')

    def _prepare_response_labels(self, response, label_col, response_col,
                                 threshold_col, fixed_threshold,
                                 binarize_method, sensitive_direction):
        if label_col in response.columns:
            return response

        if response_col is None or response_col not in response.columns:
            raise ValueError(
                f'Response file must contain `{label_col}` or provide '
                f'`response_col` that exists in the file. Current columns: '
                f'{list(response.columns)}')

        response = response.dropna(subset=[response_col]).copy()
        values = response[response_col].astype(float)

        if binarize_method == 'redcdr_ccle':
            mean = values.mean()
            std = values.std(ddof=0) + 1e-8
            response[response_col + '_zscore'] = (values - mean) / std
            response[label_col] = (
                response[response_col + '_zscore'] > fixed_threshold
            ).astype(np.int64)
            return response

        if binarize_method == 'threshold':
            if threshold_col is None or threshold_col not in response.columns:
                raise ValueError(
                    'binarize_method="threshold" needs threshold_col, for '
                    'example the drug-specific maximum screening '
                    'concentration used by GDSC/RedCDR-style preprocessing.')
            threshold = response[threshold_col].astype(float)
        elif binarize_method == 'fixed':
            threshold = fixed_threshold
        elif binarize_method == 'median':
            threshold = response.groupby(self.drug_col)[response_col].transform(
                'median').astype(float)
        else:
            raise ValueError(f'Unsupported binarize_method: {binarize_method}')

        if sensitive_direction == 'lower':
            labels = (values < threshold).astype(np.int64)
        elif sensitive_direction == 'higher':
            labels = (values > threshold).astype(np.int64)
        else:
            raise ValueError(
                'sensitive_direction must be "lower" or "higher".')

        response[label_col] = labels
        return response

    def _merge_thresholds(self, response, threshold_file, threshold_drug_col,
                          threshold_value_col, drug_col, threshold_col):
        thresholds = pd.read_csv(threshold_file)
        if threshold_drug_col not in thresholds.columns:
            raise ValueError(
                f'threshold_drug_col `{threshold_drug_col}` not found in '
                f'{threshold_file}. Current columns: {list(thresholds.columns)}')
        if threshold_value_col not in thresholds.columns:
            raise ValueError(
                f'threshold_value_col `{threshold_value_col}` not found in '
                f'{threshold_file}. Current columns: {list(thresholds.columns)}')

        threshold_table = thresholds[[threshold_drug_col,
                                      threshold_value_col]].copy()
        threshold_table[threshold_drug_col] = threshold_table[
            threshold_drug_col].astype(str)
        threshold_table = threshold_table.rename(columns={
            threshold_drug_col: drug_col,
            threshold_value_col: threshold_col,
        })
        merged = response.copy()
        merged[drug_col] = merged[drug_col].astype(str)
        merged = merged.merge(threshold_table, on=drug_col, how='left')
        missing = merged[merged[threshold_col].isna()][drug_col].unique()
        if len(missing) > 0:
            raise ValueError(
                f'Threshold file misses {len(missing)} response drugs, '
                f'for example: {list(missing[:5])}')
        return merged

    def _load_drug_features(self, response, drug_feature_file, smiles_file,
                            drug_info_file, smiles_col, drug_feature_dim):
        drug_ids = sorted(response[self.drug_col].unique())

        if drug_feature_file is not None:
            features = _read_table(drug_feature_file)
            features = features.select_dtypes(include=[np.number])
            features.index = features.index.astype(str)
            missing = sorted(set(drug_ids) - set(features.index))
            if missing:
                raise ValueError(
                    f'Drug feature file misses {len(missing)} drugs, '
                    f'for example: {missing[:5]}')
            return {
                drug_id: features.loc[drug_id].values.astype(np.float32)
                for drug_id in drug_ids
            }

        drug_text_file = smiles_file or drug_info_file
        if drug_text_file is not None:
            drug_info = pd.read_csv(drug_text_file, index_col=0)
            drug_info.index = drug_info.index.astype(str)
            missing = sorted(set(drug_ids) - set(drug_info.index))
            if missing:
                raise ValueError(
                    f'Drug info file misses {len(missing)} drugs, '
                    f'for example: {missing[:5]}')
            text_features = {}
            for drug_id in drug_ids:
                row = drug_info.loc[drug_id]
                if smiles_col in drug_info.columns:
                    text = row[smiles_col]
                else:
                    text = ' '.join([str(value) for value in row.values])
                text_features[drug_id] = _hashed_smiles(text, drug_feature_dim)
            return text_features

        eye = np.eye(len(drug_ids), dtype=np.float32)
        return {drug_id: eye[i] for i, drug_id in enumerate(drug_ids)}

    def _load_drug_graphs(self, response, smiles_file, smiles_col,
                          max_drug_nodes):
        drug_ids = sorted(response[self.drug_col].unique())
        if smiles_file is None:
            return None

        smiles = pd.read_csv(smiles_file, index_col=0)
        smiles.index = smiles.index.astype(str)
        if smiles_col not in smiles.columns:
            raise ValueError(
                f'smiles_col `{smiles_col}` not found in {smiles_file}. '
                f'Current columns: {list(smiles.columns)}')
        missing = sorted(set(drug_ids) - set(smiles.index))
        if missing:
            raise ValueError(
                f'SMILES file misses {len(missing)} drugs, '
                f'for example: {missing[:5]}')
        return {
            drug_id: _smiles_to_graph(smiles.loc[drug_id, smiles_col],
                                      max_drug_nodes)
            for drug_id in drug_ids
        }

    def __len__(self):
        return len(self.response)

    def __getitem__(self, idx):
        row = self.response.iloc[idx]
        cell_line = row[self.cell_line_col]
        drug_id = row[self.drug_col]

        if self.task == 'classification':
            label = torch.tensor(int(row[self.label_col]), dtype=torch.long)
        else:
            label = torch.tensor(float(row[self.label_col]), dtype=torch.float32)

        item = {
            'expression': torch.tensor(
                self.expression.loc[cell_line].values, dtype=torch.float32),
            'methylation': torch.tensor(
                self.methylation.loc[cell_line].values, dtype=torch.float32),
            'mutation': torch.tensor(
                self.mutation.loc[cell_line].values, dtype=torch.float32),
            'drug': torch.tensor(self.drug_features[drug_id],
                                 dtype=torch.float32),
            'gt_label': label,
        }
        if self.return_association_graph:
            item.update({
                'cell_idx': torch.tensor(
                    self.assoc_cell_to_idx.get(str(cell_line), -1),
                    dtype=torch.long),
                'assoc_drug_idx': torch.tensor(
                    self.assoc_drug_to_idx.get(str(drug_id), -1),
                    dtype=torch.long),
                'assoc_edge_index': torch.tensor(
                    self.assoc_edge_index, dtype=torch.long),
                'assoc_edge_type': torch.tensor(
                    self.assoc_edge_type, dtype=torch.long),
            })
        response_profile = self.cell_response_profiles.get(
            str(cell_line), self.default_response_profile).copy()
        drug_idx = self.response_drug_to_idx.get(str(drug_id))
        if drug_idx is not None:
            response_profile[drug_idx] = 0.0
        item['response_profile'] = torch.tensor(
            response_profile, dtype=torch.float32)
        if self.drug_graphs is not None:
            nodes, adj = self.drug_graphs[drug_id]
            item['drug_nodes'] = torch.tensor(nodes, dtype=torch.float32)
            item['drug_adj'] = torch.tensor(adj, dtype=torch.float32)
        return item

    def evaluate(self,
                 results,
                 metric='auto',
                 metric_options=None,
                 logger=None,
                 **kwargs):
        gt_labels = self.response[self.label_col].values
        pred = np.asarray(results)

        if self.task == 'regression':
            pred = pred.reshape(-1)
            return {
                'mse': mean_squared_error(gt_labels, pred),
                'rmse': mean_squared_error(gt_labels, pred, squared=False),
                'r2': r2_score(gt_labels, pred),
            }

        if pred.ndim == 1:
            pred_scores = np.stack([1.0 - pred, pred], axis=1)
        else:
            pred_scores = pred
        pred_labels = np.argmax(pred_scores, axis=1)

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
        return eval_results

