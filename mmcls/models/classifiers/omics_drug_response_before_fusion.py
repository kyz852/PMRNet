import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import CLASSIFIERS
from .base import BaseClassifier


class GroupMRBlock(nn.Module):
    """KNN max-relative convolution for one feature group.

    This first version builds the KNN graph inside the mini-batch. For thesis
    experiments, keeping a large enough batch size or moving to precomputed
    full-dataset neighbors are the two natural next steps.
    """

    def __init__(self, in_dim, hidden_dim, k=5, dropout=0.1):
        super().__init__()
        self.k = k
        self.update = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x):
        batch_size = x.size(0)
        if batch_size <= 1 or self.k <= 0:
            max_relative = torch.zeros_like(x)
        else:
            normalized = F.normalize(x, p=2, dim=1)
            sim = normalized @ normalized.t()
            sim.fill_diagonal_(-float('inf'))
            k = min(self.k, batch_size - 1)
            neighbor_index = sim.topk(k=k, dim=1).indices
            neighbors = x[neighbor_index]
            center = x.unsqueeze(1)
            max_relative = (neighbors - center).max(dim=1).values

        return self.update(torch.cat([x, max_relative], dim=1))


class OmicsBranch(nn.Module):
    """Split one omics vector into feature groups and encode each group."""

    def __init__(self, in_dim, num_groups, k, hidden_dim, out_dim, dropout,
                 group_sizes=None):
        super().__init__()
        self.in_dim = in_dim
        if group_sizes is None:
            self.num_groups = min(num_groups, in_dim)
            self.group_sizes = self._build_group_sizes(in_dim, self.num_groups)
        else:
            self.group_sizes = [int(size) for size in group_sizes if size > 0]
            self.num_groups = len(self.group_sizes)
            if sum(self.group_sizes) != in_dim:
                raise ValueError(
                    f'Group sizes sum to {sum(self.group_sizes)}, '
                    f'but in_dim is {in_dim}.')
        self.blocks = nn.ModuleList([
            GroupMRBlock(group_dim, hidden_dim, k=k, dropout=dropout)
            for group_dim in self.group_sizes
        ])
        self.project = nn.Sequential(
            nn.Linear(hidden_dim * self.num_groups, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _build_group_sizes(in_dim, num_groups):
        base = in_dim // num_groups
        remainder = in_dim % num_groups
        return [
            base + (1 if group_id < remainder else 0)
            for group_id in range(num_groups)
        ]

    def forward(self, x):
        group_features = torch.split(x, self.group_sizes, dim=1)
        encoded_groups = [
            block(group_x)
            for block, group_x in zip(self.blocks, group_features)
        ]
        return self.project(torch.cat(encoded_groups, dim=1))


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        x = torch.bmm(adj, x)
        x = self.linear(x)
        x = self.norm(x)
        x = F.gelu(x)
        return self.dropout(x)


class DrugGCNEncoder(nn.Module):
    """Molecular graph encoder for SMILES-derived atom graphs."""

    def __init__(self, node_dim=32, hidden_dim=128, out_dim=128,
                 num_layers=3, dropout=0.1):
        super().__init__()
        layers = []
        in_dim = node_dim
        for _ in range(num_layers):
            layers.append(GraphConvLayer(in_dim, hidden_dim, dropout))
            in_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.project = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, nodes, adj):
        x = nodes
        for layer in self.layers:
            x = layer(x, adj)
        mask = (nodes.abs().sum(dim=-1, keepdim=True) > 0).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (x * mask).sum(dim=1) / denom
        return self.project(pooled)


@CLASSIFIERS.register_module()
class OmicsDrugResponseModel(BaseClassifier):
    """Three-omics grouped MR encoder plus drug response predictor."""

    def __init__(self,
                 expression_dim,
                 methylation_dim,
                 mutation_dim,
                 drug_dim,
                 expr_groups=8,
                 meth_groups=8,
                 mut_groups=32,
                 expr_group_sizes=None,
                 meth_group_sizes=None,
                 mut_group_sizes=None,
                 k=5,
                 omics_hidden_dim=128,
                 omics_out_dim=128,
                 drug_hidden_dim=128,
                 drug_out_dim=128,
                 drug_encoder_type='gcn',
                 drug_node_dim=32,
                 drug_gcn_layers=3,
                 fusion_hidden_dim=128,
                 num_classes=2,
                 task='classification',
                 dropout=0.1,
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if pretrained is not None:
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        self.task = task
        self.num_classes = num_classes

        self.expression_encoder = OmicsBranch(
            expression_dim, expr_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=expr_group_sizes)
        self.methylation_encoder = OmicsBranch(
            methylation_dim, meth_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=meth_group_sizes)
        self.mutation_encoder = OmicsBranch(
            mutation_dim, mut_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=mut_group_sizes)
        self.drug_encoder_type = drug_encoder_type
        if drug_encoder_type == 'gcn':
            self.drug_encoder = DrugGCNEncoder(
                node_dim=drug_node_dim,
                hidden_dim=drug_hidden_dim,
                out_dim=drug_out_dim,
                num_layers=drug_gcn_layers,
                dropout=dropout)
            self.drug_vector_encoder = nn.Sequential(
                nn.Linear(drug_dim, drug_hidden_dim),
                nn.LayerNorm(drug_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(drug_hidden_dim, drug_out_dim),
                nn.GELU(),
            )
        else:
            self.drug_encoder = nn.Sequential(
                nn.Linear(drug_dim, drug_hidden_dim),
                nn.LayerNorm(drug_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(drug_hidden_dim, drug_out_dim),
                nn.GELU(),
            )
            self.drug_vector_encoder = self.drug_encoder

        fusion_dim = omics_out_dim * 3 + drug_out_dim
        output_dim = num_classes if task == 'classification' else 1
        self.predictor = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, output_dim),
        )

    def extract_feat(self,
                     expression,
                     methylation,
                     mutation,
                     drug,
                     drug_nodes=None,
                     drug_adj=None,
                     **kwargs):
        expression_feat = self.expression_encoder(expression)
        methylation_feat = self.methylation_encoder(methylation)
        mutation_feat = self.mutation_encoder(mutation)
        if (self.drug_encoder_type == 'gcn'
                and drug_nodes is not None
                and drug_adj is not None):
            drug_feat = self.drug_encoder(drug_nodes, drug_adj)
        else:
            drug_feat = self.drug_vector_encoder(drug)
        return torch.cat(
            [expression_feat, methylation_feat, mutation_feat, drug_feat],
            dim=1)

    def forward_train(self, expression, methylation, mutation, drug, gt_label,
                      drug_nodes=None, drug_adj=None, **kwargs):
        feat = self.extract_feat(
            expression,
            methylation,
            mutation,
            drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj)
        pred = self.predictor(feat)

        if self.task == 'classification':
            loss = F.cross_entropy(pred, gt_label.view(-1).long())
            return {'loss': loss}

        pred = pred.view(-1)
        loss = F.mse_loss(pred, gt_label.view(-1).float())
        return {'loss': loss}

    def simple_test(self,
                    expression,
                    methylation,
                    mutation,
                    drug,
                    drug_nodes=None,
                    drug_adj=None,
                    **kwargs):
        feat = self.extract_feat(
            expression,
            methylation,
            mutation,
            drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj)
        pred = self.predictor(feat)
        if self.task == 'classification':
            return F.softmax(pred, dim=1).detach().cpu().numpy()
        return pred.view(-1).detach().cpu().numpy()

    def forward(self,
                expression,
                methylation,
                mutation,
                drug,
                drug_nodes=None,
                drug_adj=None,
                gt_label=None,
                return_loss=True,
                **kwargs):
        if return_loss:
            return self.forward_train(expression, methylation, mutation, drug,
                                      gt_label, drug_nodes=drug_nodes,
                                      drug_adj=drug_adj, **kwargs)
        return self.simple_test(expression, methylation, mutation, drug,
                                drug_nodes=drug_nodes, drug_adj=drug_adj,
                                **kwargs)

    def train_step(self, data, optimizer=None, **kwargs):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)
        return dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=int(data['gt_label'].size(0)))

    def val_step(self, data, optimizer=None, **kwargs):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)
        return dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=int(data['gt_label'].size(0)))
