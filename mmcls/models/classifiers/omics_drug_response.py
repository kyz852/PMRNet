import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ..builder import CLASSIFIERS
from .base import BaseClassifier

try:
    from mmcv.runner import auto_fp16
except ImportError:
    from mmcls.core import auto_fp16


class GroupMRBlock(nn.Module):
    """KNN max-relative convolution for one feature group.

    This first version builds the KNN graph inside the mini-batch. For thesis
    experiments, keeping a large enough batch size or moving to precomputed
    full-dataset neighbors are the two natural next steps.
    """

    _debug_printed = False
    _global_debug_printed = False
    _a2_debug_used = False
    _a2_debug_resp_abs_mean = 0.0
    _a2_debug_weight_std = 0.0
    _a2_debug_mode = 'hard_topk'
    _a2_debug_topk_source = 's_final'
    _a2_debug_edge_weight_min = 0.0
    _a2_debug_edge_weight_max = 0.0
    _a2_debug_edge_weight_row_sum_mean = 0.0
    _a2_debug_edge_weight_shape = ()
    _a2_debug_beta = 0.0
    _a2_debug_edge_gate = 0.0
    _record_a2_debug_tensors = False
    _a2_debug_tensors = {}

    def __init__(self,
                 in_dim,
                 hidden_dim,
                 k=5,
                 dropout=0.1,
                 use_response_aware_knn=False,
                 response_knn_alpha=0.7,
                 response_knn_beta=0.3,
                 response_aware_mode='hard_topk',
                 response_aware_beta=None,
                 response_aware_edge_gate_init=0.1,
                 use_global_response_knn=False,
                 global_knn_alpha=0.8,
                 global_knn_beta=0.2,
                 use_max_relative_conv=True,
                 mr_scale=1.0,
                 use_explicit_mr_residual=False):
        super().__init__()
        self.k = k
        self.use_max_relative_conv = use_max_relative_conv
        self.mr_scale = float(mr_scale)
        self.use_explicit_mr_residual = use_explicit_mr_residual
        self.use_response_aware_knn = use_response_aware_knn
        self.response_knn_alpha = response_knn_alpha
        self.response_knn_beta = response_knn_beta
        self.response_aware_mode = response_aware_mode
        self.response_aware_beta = (
            response_knn_beta if response_aware_beta is None
            else response_aware_beta)
        self.response_aware_edge_gate_init = float(
            response_aware_edge_gate_init)
        if response_aware_mode not in ('hard_topk', 'edge_reweight'):
            raise ValueError(
                'response_aware_mode must be "hard_topk" or '
                f'"edge_reweight", got {response_aware_mode}.')
        self.use_global_response_knn = use_global_response_knn
        self.global_knn_alpha = global_knn_alpha
        self.global_knn_beta = global_knn_beta
        update_in_dim = in_dim * 2 if use_max_relative_conv else in_dim
        self.update = nn.Sequential(
            nn.Linear(update_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        if use_max_relative_conv and use_explicit_mr_residual:
            self.base_update = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.relative_update = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
        else:
            self.base_update = None
            self.relative_update = None

    def _edge_reweight_relative(self,
                                x,
                                neighbors,
                                center,
                                topk_result,
                                sim_resp,
                                response_knn_gate=None):
        neighbor_index = topk_result.indices
        omics_neighbor = topk_result.values
        resp_neighbor = sim_resp.gather(1, neighbor_index)
        a2_neighbor = omics_neighbor * resp_neighbor
        beta = torch.as_tensor(
            self.response_aware_beta, device=x.device, dtype=x.dtype)
        edge_score = omics_neighbor + beta * a2_neighbor
        edge_weight = torch.softmax(edge_score, dim=1)
        relative = neighbors - center
        relative_max = relative.max(dim=1).values
        relative_a2 = (relative * edge_weight.unsqueeze(-1)).sum(dim=1)
        if response_knn_gate is not None:
            edge_gate = response_knn_gate.to(device=x.device, dtype=x.dtype)
        else:
            edge_gate = torch.as_tensor(
                self.response_aware_edge_gate_init,
                device=x.device,
                dtype=x.dtype)
        GroupMRBlock._a2_debug_weight_std = float(
            edge_weight.detach().std().cpu())
        GroupMRBlock._a2_debug_edge_weight_min = float(
            edge_weight.detach().min().cpu())
        GroupMRBlock._a2_debug_edge_weight_max = float(
            edge_weight.detach().max().cpu())
        GroupMRBlock._a2_debug_edge_weight_row_sum_mean = float(
            edge_weight.detach().sum(dim=1).mean().cpu())
        GroupMRBlock._a2_debug_edge_weight_shape = tuple(edge_weight.shape)
        GroupMRBlock._a2_debug_beta = float(beta.detach().cpu())
        GroupMRBlock._a2_debug_edge_gate = float(edge_gate.detach().cpu())
        if GroupMRBlock._record_a2_debug_tensors:
            GroupMRBlock._a2_debug_tensors = dict(
                neighbor_index=neighbor_index.detach().cpu(),
                omics_neighbor=omics_neighbor.detach().cpu(),
                resp_neighbor=resp_neighbor.detach().cpu(),
                a2_neighbor=a2_neighbor.detach().cpu(),
                edge_weight=edge_weight.detach().cpu(),
                edge_score=edge_score.detach().cpu())
        return relative_max + edge_gate * relative_a2

    def _batch_knn_max_relative(self,
                                x,
                                response_profile=None,
                                response_knn_gate=None):
        batch_size = x.size(0)
        if batch_size <= 1 or self.k <= 0:
            return torch.zeros_like(x)

        normalized = F.normalize(x, p=2, dim=1)
        sim_omics = normalized @ normalized.t()
        sim = sim_omics
        sim_resp = None
        has_response = (
            self.use_response_aware_knn
            and response_profile is not None
            and response_profile.numel() > 0)
        if has_response:
            response_profile = response_profile.to(
                device=x.device, dtype=x.dtype)
            resp_normalized = F.normalize(response_profile, p=2, dim=1)
            sim_resp = resp_normalized @ resp_normalized.t()
            GroupMRBlock._a2_debug_used = True
            GroupMRBlock._a2_debug_resp_abs_mean = float(
                sim_resp.detach().abs().mean().cpu())
            GroupMRBlock._a2_debug_mode = self.response_aware_mode
            if self.response_aware_mode == 'hard_topk':
                beta = self.response_knn_beta
                if response_knn_gate is not None:
                    beta = beta * response_knn_gate.to(device=x.device,
                                                       dtype=x.dtype)
                sim = (self.response_knn_alpha * sim_omics
                       + beta * sim_resp)
                GroupMRBlock._a2_debug_topk_source = 's_final'
            else:
                GroupMRBlock._a2_debug_topk_source = 's_omics'
            if not GroupMRBlock._debug_printed:
                print('response-aware KNN enabled')
                print(
                    f'alpha={self.response_knn_alpha}, '
                    f'beta={self.response_knn_beta}')
                print(f'response_aware_mode={self.response_aware_mode}')
                print(f'response_aware_beta={self.response_aware_beta}')
                print(
                    'response_profile shape: '
                    f'{tuple(response_profile.shape)}')
                print(f'batch S_omics shape: {tuple(sim_omics.shape)}')
                print(f'batch S_resp shape: {tuple(sim_resp.shape)}')
                print(f'batch S_final shape: {tuple(sim.shape)}')
                GroupMRBlock._debug_printed = True
        if has_response and self.response_aware_mode == 'edge_reweight':
            sim_omics = sim_omics.masked_fill(
                torch.eye(
                    batch_size, device=x.device, dtype=torch.bool),
                -float('inf'))
            k = min(self.k, batch_size - 1)
            topk_result = sim_omics.topk(k=k, dim=1)
            neighbor_index = topk_result.indices
            neighbors = x[neighbor_index]
            center = x.unsqueeze(1)
            return self._edge_reweight_relative(
                x,
                neighbors,
                center,
                topk_result,
                sim_resp,
                response_knn_gate=response_knn_gate)
        sim.fill_diagonal_(-float('inf'))
        k = min(self.k, batch_size - 1)
        topk_result = sim.topk(k=k, dim=1)
        neighbor_index = topk_result.indices
        neighbors = x[neighbor_index]
        center = x.unsqueeze(1)
        relative = neighbors - center
        if response_knn_gate is not None and has_response:
            score_weight = torch.softmax(topk_result.values, dim=1) * k
            GroupMRBlock._a2_debug_weight_std = float(
                score_weight.detach().std().cpu())
            relative = relative * score_weight.unsqueeze(-1)
        return relative.max(dim=1).values

    def _global_knn_max_relative(self,
                                 x,
                                 response_profile=None,
                                 bank_x=None,
                                 bank_response=None,
                                 cell_idx=None,
                                 bank_cell_idx=None,
                                 response_knn_gate=None):
        if (not self.use_global_response_knn or bank_x is None
                or bank_x.numel() == 0 or self.k <= 0):
            return None
        bank_x = bank_x.to(device=x.device, dtype=x.dtype)
        normalized = F.normalize(x, p=2, dim=1)
        bank_normalized = F.normalize(bank_x, p=2, dim=1)
        sim_omics = normalized @ bank_normalized.t()
        sim = sim_omics
        sim_resp = None
        has_response = (
            self.use_response_aware_knn
            and response_profile is not None
            and bank_response is not None
            and response_profile.numel() > 0
            and bank_response.numel() > 0)
        if has_response:
            response_profile = response_profile.to(
                device=x.device, dtype=x.dtype)
            bank_response = bank_response.to(device=x.device, dtype=x.dtype)
            resp_normalized = F.normalize(response_profile, p=2, dim=1)
            bank_resp_normalized = F.normalize(bank_response, p=2, dim=1)
            sim_resp = resp_normalized @ bank_resp_normalized.t()
            GroupMRBlock._a2_debug_used = True
            GroupMRBlock._a2_debug_resp_abs_mean = float(
                sim_resp.detach().abs().mean().cpu())
            GroupMRBlock._a2_debug_mode = self.response_aware_mode
            if self.response_aware_mode == 'hard_topk':
                beta = self.global_knn_beta
                if response_knn_gate is not None:
                    beta = beta * response_knn_gate.to(device=x.device,
                                                       dtype=x.dtype)
                sim = (self.global_knn_alpha * sim_omics
                       + beta * sim_resp)
                GroupMRBlock._a2_debug_topk_source = 's_final'
            else:
                GroupMRBlock._a2_debug_topk_source = 's_omics'
        if cell_idx is not None and bank_cell_idx is not None:
            cell_idx = cell_idx.to(device=x.device, dtype=torch.long).view(-1)
            bank_cell_idx = bank_cell_idx.to(
                device=x.device, dtype=torch.long).view(-1)
            self_mask = (
                cell_idx[:, None].eq(bank_cell_idx[None, :])
                & (cell_idx[:, None] >= 0))
            sim = sim.masked_fill(self_mask, -float('inf'))
            sim_omics = sim_omics.masked_fill(self_mask, -float('inf'))
        k = min(self.k, bank_x.size(0))
        if k <= 0:
            return None
        topk_result = (
            sim_omics.topk(k=k, dim=1)
            if has_response and self.response_aware_mode == 'edge_reweight'
            else sim.topk(k=k, dim=1))
        neighbor_index = topk_result.indices
        neighbors = bank_x[neighbor_index]
        center = x.unsqueeze(1)
        if (not GroupMRBlock._global_debug_printed
                and self.use_global_response_knn):
            print('global response-aware KNN enabled')
            print(f'global_knn_alpha={self.global_knn_alpha}')
            print(f'global_knn_beta={self.global_knn_beta}')
            print(f'global bank_x shape={tuple(bank_x.shape)}')
            if has_response:
                print(f'global bank_response shape={tuple(bank_response.shape)}')
            GroupMRBlock._global_debug_printed = True
        relative = neighbors - center
        if has_response and self.response_aware_mode == 'edge_reweight':
            return self._edge_reweight_relative(
                x,
                neighbors,
                center,
                topk_result,
                sim_resp,
                response_knn_gate=response_knn_gate)
        if response_knn_gate is not None and has_response:
            score_weight = torch.softmax(topk_result.values, dim=1) * k
            GroupMRBlock._a2_debug_weight_std = float(
                score_weight.detach().std().cpu())
            relative = relative * score_weight.unsqueeze(-1)
        return relative.max(dim=1).values

    def forward(self,
                x,
                response_profile=None,
                bank_x=None,
                bank_response=None,
                cell_idx=None,
                bank_cell_idx=None,
                max_relative_gate=None,
                response_knn_gate=None):
        if not self.use_max_relative_conv:
            return self.update(x)

        max_relative = self._global_knn_max_relative(
            x,
            response_profile=response_profile,
            bank_x=bank_x,
            bank_response=bank_response,
            cell_idx=cell_idx,
            bank_cell_idx=bank_cell_idx,
            response_knn_gate=response_knn_gate)
        if max_relative is None:
            max_relative = self._batch_knn_max_relative(
                x,
                response_profile=response_profile,
                response_knn_gate=response_knn_gate)
        if max_relative_gate is not None:
            max_relative = max_relative * max_relative_gate.to(
                device=x.device, dtype=x.dtype)
        if self.use_explicit_mr_residual:
            mr_scale = max_relative.new_tensor(self.mr_scale)
            return self.base_update(x) + mr_scale * self.relative_update(
                max_relative)
        if self.mr_scale != 1.0:
            max_relative = max_relative * max_relative.new_tensor(
                self.mr_scale)

        return self.update(torch.cat([x, max_relative], dim=1))


class OmicsBranch(nn.Module):
    """Split one omics vector into feature groups and encode each group."""

    def __init__(self,
                 in_dim,
                 num_groups,
                 k,
                 hidden_dim,
                 out_dim,
                 dropout,
                 group_sizes=None,
                 use_response_aware_knn=False,
                 response_knn_alpha=0.7,
                 response_knn_beta=0.3,
                 response_aware_mode='hard_topk',
                 response_aware_beta=None,
                 response_aware_edge_gate_init=0.1,
                 use_global_response_knn=False,
                 global_knn_alpha=0.8,
                 global_knn_beta=0.2,
                 use_max_relative_conv=True,
                 mr_scale=1.0,
                 use_explicit_mr_residual=False):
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
            GroupMRBlock(
                group_dim,
                hidden_dim,
                k=k,
                dropout=dropout,
                use_response_aware_knn=use_response_aware_knn,
                response_knn_alpha=response_knn_alpha,
                response_knn_beta=response_knn_beta,
                response_aware_mode=response_aware_mode,
                response_aware_beta=response_aware_beta,
                response_aware_edge_gate_init=response_aware_edge_gate_init,
                use_global_response_knn=use_global_response_knn,
                global_knn_alpha=global_knn_alpha,
                global_knn_beta=global_knn_beta,
                use_max_relative_conv=use_max_relative_conv,
                mr_scale=mr_scale,
                use_explicit_mr_residual=use_explicit_mr_residual)
            for group_dim in self.group_sizes
        ])
        if hidden_dim == out_dim:
            self.token_project = nn.Identity()
        else:
            self.token_project = nn.Linear(hidden_dim, out_dim)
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

    def forward(self,
                x,
                return_tokens=False,
                response_profile=None,
                bank_omics=None,
                bank_response=None,
                cell_idx=None,
                bank_cell_idx=None,
                max_relative_gate=None,
                response_knn_gate=None):
        group_features = torch.split(x, self.group_sizes, dim=1)
        bank_group_features = (
            torch.split(bank_omics, self.group_sizes, dim=1)
            if bank_omics is not None else [None] * len(self.group_sizes))
        encoded_groups = [
            block(
                group_x,
                response_profile=response_profile,
                bank_x=bank_group_x,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
            for block, group_x, bank_group_x in zip(
                self.blocks, group_features, bank_group_features)
        ]
        omics_feat = self.project(torch.cat(encoded_groups, dim=1))
        if not return_tokens:
            return omics_feat

        group_tokens = torch.stack([
            self.token_project(group_feat)
            for group_feat in encoded_groups
        ], dim=1)
        return omics_feat, group_tokens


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


class GatedGINLayer(nn.Module):
    """GIN-style message passing with a residual gate."""

    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.update = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj):
        agg = torch.bmm(adj, h)
        candidate = self.update((1.0 + self.eps) * h + agg)
        gate = torch.sigmoid(self.gate(torch.cat([h, agg], dim=-1)))
        mixed = gate * candidate + (1.0 - gate) * h
        return self.norm(h + self.dropout(F.gelu(mixed)))


class EnhancedDrugGraphEncoder(nn.Module):
    """Lightweight GIN/GAT-inspired drug graph encoder without PyG."""

    _debug_printed = False

    def __init__(self,
                 node_dim=32,
                 hidden_dim=128,
                 num_layers=3,
                 dropout=0.1,
                 readout='mean_max',
                 out_dim=128):
        super().__init__()
        self.readout = readout
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            GatedGINLayer(hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        readout_dim = hidden_dim * 2 if readout == 'mean_max' else hidden_dim
        self.readout_proj = nn.Sequential(
            nn.Linear(readout_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, nodes, adj):
        mask = (nodes.abs().sum(dim=-1, keepdim=True) > 0).float()
        h = self.node_proj(nodes)
        for layer in self.layers:
            h = layer(h, adj)
        denom = mask.sum(dim=1).clamp_min(1.0)
        mean_pool = (h * mask).sum(dim=1) / denom
        if self.readout == 'mean_max':
            neg_inf = torch.finfo(h.dtype).min
            max_pool = h.masked_fill(mask <= 0, neg_inf).max(dim=1).values
            max_pool = torch.where(torch.isfinite(max_pool), max_pool,
                                   torch.zeros_like(max_pool))
            pooled = torch.cat([mean_pool, max_pool], dim=1)
        else:
            pooled = mean_pool
        drug_emb = self.readout_proj(pooled)
        if not EnhancedDrugGraphEncoder._debug_printed:
            print('use_enhanced_drug_encoder=True')
            print('drug_encoder_type=gin_gat')
            print(f'drug node feature shape={tuple(nodes.shape)}')
            print(f'drug_emb shape={tuple(drug_emb.shape)}')
            EnhancedDrugGraphEncoder._debug_printed = True
        return drug_emb


class EnhancedDrugMLPEncoder(nn.Module):
    """Configurable MLP encoder for fixed drug feature vectors."""

    _debug_printed = False

    def __init__(self,
                 in_dim,
                 hidden_dim=512,
                 out_dim=128,
                 num_layers=2,
                 dropout=0.1,
                 norm='layernorm',
                 residual=True):
        super().__init__()
        if num_layers < 2:
            raise ValueError(
                'enhanced_drug_mlp_layers must be at least 2, '
                f'got {num_layers}.')
        if norm not in ('layernorm', 'batchnorm', 'none'):
            raise ValueError(
                'enhanced_drug_mlp_norm must be one of "layernorm", '
                f'"batchnorm", or "none", got {norm}.')

        self.num_layers = num_layers
        self.residual = residual
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        layers = []
        for layer_idx in range(num_layers):
            in_features = dims[layer_idx]
            out_features = dims[layer_idx + 1]
            layers.append(nn.Linear(in_features, out_features))
            if norm == 'layernorm':
                layers.append(nn.LayerNorm(out_features))
            elif norm == 'batchnorm':
                layers.append(nn.BatchNorm1d(out_features))
            if layer_idx < num_layers - 1:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.encoder = nn.Sequential(*layers)
        if residual:
            if in_dim == out_dim:
                self.residual_proj = nn.Identity()
            else:
                self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = None
        self.out_act = nn.GELU()

    def forward(self, drug):
        encoded = self.encoder(drug)
        if self.residual_proj is not None:
            encoded = encoded + self.residual_proj(drug)
        encoded = self.out_act(encoded)
        if not EnhancedDrugMLPEncoder._debug_printed:
            print('use_enhanced_drug_mlp=True')
            print(f'drug vector shape={tuple(drug.shape)}')
            print(f'enhanced drug_emb shape={tuple(encoded.shape)}')
            print(f'enhanced_drug_mlp_layers={self.num_layers}')
            print(f'enhanced_drug_mlp_residual={self.residual}')
            EnhancedDrugMLPEncoder._debug_printed = True
        return encoded


class PathwayGuidedCrossAttentionFusion(nn.Module):
    """Use drug embedding as query over pooled omics embeddings."""

    def __init__(self, embed_dim, fusion_hidden_dim, dropout=0.1):
        super().__init__()
        self.scale = math.sqrt(embed_dim)
        self.project = nn.Sequential(
            nn.Linear(embed_dim * 2, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.last_attn = None

    def forward(self, omics_tokens, drug_feat):
        query = drug_feat.unsqueeze(1)
        attn = torch.softmax(
            torch.bmm(query, omics_tokens.transpose(1, 2)) / self.scale,
            dim=-1)
        context = torch.bmm(attn, omics_tokens).squeeze(1)
        self.last_attn = attn.detach()
        return self.project(torch.cat([drug_feat, context], dim=1))


class BidirectionalGatedFusion(nn.Module):
    """Enhance the original fused representation with gated interactions."""

    _debug_printed = False

    def __init__(self, embed_dim=128, hidden_dim=128, dropout=0.1):
        super().__init__()
        raw_dim = embed_dim * 5
        self.candidate = nn.Sequential(
            nn.Linear(raw_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gate = nn.Linear(raw_dim, hidden_dim)

    def forward(self, omics_emb, drug_emb, original_fused):
        fusion_raw = torch.cat([
            omics_emb,
            drug_emb,
            torch.abs(omics_emb - drug_emb),
            omics_emb * drug_emb,
            original_fused,
        ], dim=1)
        candidate = self.candidate(fusion_raw)
        gate = torch.sigmoid(self.gate(fusion_raw))
        enhanced = gate * candidate + (1.0 - gate) * original_fused
        if not BidirectionalGatedFusion._debug_printed:
            print('use_enhanced_fusion=True')
            print('fusion_type=bidirectional_gated')
            print(f'original_fused shape={tuple(original_fused.shape)}')
            print(f'enhanced_fused shape={tuple(enhanced.shape)}')
            print(
                f'fusion gate mean={float(gate.mean().detach().cpu()):.6f}, '
                f'std={float(gate.std().detach().cpu()):.6f}')
            BidirectionalGatedFusion._debug_printed = True
        return enhanced, gate


class AssociationGraphEncoder(nn.Module):
    """Lightweight train-only cell-drug association graph encoder."""

    _debug_printed = False

    def __init__(self,
                 num_cells,
                 num_drugs,
                 hidden_dim=128,
                 num_layers=1,
                 dropout=0.1,
                 resistant_edge_weight=1.0,
                 sensitive_edge_weight=1.0):
        super().__init__()
        self.num_cells = int(num_cells)
        self.num_drugs = int(num_drugs)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.resistant_edge_weight = float(resistant_edge_weight)
        self.sensitive_edge_weight = float(sensitive_edge_weight)
        if self.num_cells <= 0 or self.num_drugs <= 0:
            raise ValueError(
                'AssociationGraphEncoder needs positive num_cells and '
                f'num_drugs, got {num_cells}, {num_drugs}.')
        self.cell_embedding = nn.Embedding(self.num_cells, hidden_dim)
        self.drug_embedding = nn.Embedding(self.num_drugs, hidden_dim)
        self.resistant_linears = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(num_layers)
        ])
        self.sensitive_linears = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def _prepare_graph(self, edge_index, edge_type, device):
        if edge_index.dim() == 3:
            edge_index = edge_index[0]
        if edge_type.dim() == 2:
            edge_type = edge_type[0]
        edge_index = edge_index.to(device=device, dtype=torch.long)
        edge_type = edge_type.to(device=device, dtype=torch.long)
        return edge_index, edge_type

    def _mask_batch_edges(self, edge_index, edge_type, cell_idx, drug_idx):
        if cell_idx is None or drug_idx is None:
            return edge_index, edge_type
        valid = (cell_idx >= 0) & (drug_idx >= 0)
        if not valid.any():
            return edge_index, edge_type

        src = edge_index[0]
        dst = edge_index[1]
        keep = torch.ones(edge_type.size(0), dtype=torch.bool,
                          device=edge_type.device)
        drug_global = self.num_cells + drug_idx[valid]
        for c_idx, d_idx in zip(cell_idx[valid], drug_global):
            forward_edge = (src == c_idx) & (dst == d_idx)
            backward_edge = (src == d_idx) & (dst == c_idx)
            keep &= ~(forward_edge | backward_edge)
        return edge_index[:, keep], edge_type[keep]

    def forward(self,
                edge_index,
                edge_type,
                cell_idx,
                drug_idx,
                mask_batch_edges=False,
                return_all=False):
        device = self.cell_embedding.weight.device
        edge_index, edge_type = self._prepare_graph(edge_index, edge_type, device)
        cell_idx = cell_idx.to(device=device, dtype=torch.long)
        drug_idx = drug_idx.to(device=device, dtype=torch.long)
        if mask_batch_edges:
            edge_index, edge_type = self._mask_batch_edges(
                edge_index, edge_type, cell_idx, drug_idx)

        h = torch.cat(
            [self.cell_embedding.weight, self.drug_embedding.weight], dim=0)
        for layer_idx in range(self.num_layers):
            src = edge_index[0]
            dst = edge_index[1]
            src_feat = h[src]
            msg = torch.zeros_like(src_feat)
            resistant_mask = edge_type == 0
            sensitive_mask = edge_type == 1
            if resistant_mask.any():
                resistant_msg = self.resistant_linears[layer_idx](
                    src_feat[resistant_mask]).to(dtype=msg.dtype)
                msg[resistant_mask] = resistant_msg
            if sensitive_mask.any():
                sensitive_msg = self.sensitive_linears[layer_idx](
                    src_feat[sensitive_mask]).to(dtype=msg.dtype)
                msg[sensitive_mask] = sensitive_msg
            edge_weight = torch.where(
                sensitive_mask,
                msg.new_tensor(self.sensitive_edge_weight),
                msg.new_tensor(self.resistant_edge_weight))

            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg * edge_weight.unsqueeze(1))
            degree = torch.zeros(h.size(0), 1, device=device, dtype=h.dtype)
            degree.index_add_(
                0, dst, edge_weight.unsqueeze(1).to(dtype=h.dtype))
            agg = agg / degree.clamp_min(1.0)
            h = self.norms[layer_idx](h + self.dropout(F.gelu(agg)))

        cell_embeddings = h[:self.num_cells]
        drug_embeddings = h[self.num_cells:self.num_cells + self.num_drugs]

        valid_cells = cell_idx >= 0
        valid_drugs = drug_idx >= 0
        batch_cell = torch.zeros(
            cell_idx.size(0), self.hidden_dim, device=device, dtype=h.dtype)
        batch_drug = torch.zeros(
            drug_idx.size(0), self.hidden_dim, device=device, dtype=h.dtype)
        if valid_cells.any():
            batch_cell[valid_cells] = cell_embeddings[
                cell_idx[valid_cells]].to(dtype=batch_cell.dtype)
        if valid_drugs.any():
            batch_drug[valid_drugs] = drug_embeddings[
                drug_idx[valid_drugs]].to(dtype=batch_drug.dtype)

        if not AssociationGraphEncoder._debug_printed:
            sensitive_edges = int((edge_type == 1).sum().item())
            resistant_edges = int((edge_type == 0).sum().item())
            print('association graph enabled')
            print(f'num_cells={self.num_cells}')
            print(f'num_drugs={self.num_drugs}')
            print(f'num_edges={edge_type.numel()}')
            print(f'sensitive_edges={sensitive_edges}')
            print(f'resistant_edges={resistant_edges}')
            print(f'sensitive_edge_weight={self.sensitive_edge_weight}')
            print(f'resistant_edge_weight={self.resistant_edge_weight}')
            print(f'batch cell_idx shape={tuple(cell_idx.shape)}')
            print(f'batch drug_idx shape={tuple(drug_idx.shape)}')
            print(f'cell_assoc_emb shape={tuple(batch_cell.shape)}')
            print(f'drug_assoc_emb shape={tuple(batch_drug.shape)}')
            AssociationGraphEncoder._debug_printed = True

        if return_all:
            return dict(
                cell_assoc_emb=batch_cell,
                drug_assoc_emb=batch_drug,
                all_cell_assoc_emb=cell_embeddings,
                all_drug_assoc_emb=drug_embeddings,
                edge_index=edge_index,
                edge_type=edge_type)
        return batch_cell, batch_drug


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
                 fusion_type='concat',
                 cross_attn_residual_scale=0.05,
                 num_classes=2,
                 task='classification',
                 class_weight=None,
                 use_response_aware_knn=False,
                 response_knn_alpha=0.7,
                 response_knn_beta=0.3,
                 response_aware_mode='hard_topk',
                 response_aware_beta=None,
                 response_aware_edge_gate_init=0.1,
                 use_association_graph=False,
                 assoc_num_cells=0,
                 assoc_num_drugs=0,
                 assoc_hidden_dim=128,
                 assoc_num_layers=1,
                 assoc_dropout=0.1,
                 assoc_resistant_edge_weight=1.0,
                 assoc_sensitive_edge_weight=1.0,
                 assoc_fusion_type='concat',
                 assoc_mask_current_edges=True,
                 use_dual_relation_head=False,
                 relation_scorer_type='mlp',
                 relation_logit_init=0.1,
                 relation_logit_weight=0.3,
                 use_learnable_relation_gate=True,
                 use_matrix_recon_loss=False,
                 matrix_recon_loss_weight=0.1,
                 matrix_recon_num_pos=256,
                 matrix_recon_num_neg=256,
                 matrix_recon_sampler='balanced',
                 matrix_recon_pos_weight=None,
                 use_enhanced_drug_encoder=False,
                 drug_num_layers=3,
                 drug_dropout=0.1,
                 drug_readout='mean_max',
                 use_enhanced_drug_mlp=False,
                 enhanced_drug_mlp_hidden=512,
                 enhanced_drug_mlp_layers=2,
                 enhanced_drug_mlp_dropout=0.1,
                 enhanced_drug_mlp_norm='layernorm',
                 enhanced_drug_mlp_residual=True,
                 use_enhanced_fusion=False,
                 fusion_dropout=0.1,
                 dropout=0.1,
                 loss_type='ce',
                 focal_gamma=2.0,
                 focal_alpha=None,
                 asym_gamma_pos=0.0,
                 asym_gamma_neg=4.0,
                 asym_clip=0.05,
                 asym_alpha_pos=1.0,
                 asym_alpha_neg=1.0,
                 use_response_contrastive_loss=False,
                 contrastive_loss_weight=0.1,
                 contrastive_temperature=0.2,
                 contrastive_dim=128,
                 contrastive_use_drug=True,
                 contrastive_drug_fallback=True,
                 contrastive_pos_anchor_weight=2.0,
                 contrastive_neg_anchor_weight=0.25,
                 use_response_triplet_loss=False,
                 triplet_loss_weight=0.05,
                 triplet_margin=0.3,
                 triplet_use_drug=True,
                 triplet_drug_fallback=True,
                 triplet_pos_anchor_only=True,
                 use_moli_triplet=False,
                 moli_triplet_weight=0.01,
                 moli_triplet_margin=0.2,
                 moli_triplet_scope='same_drug',
                 moli_triplet_distance='cosine',
                 use_max_relative_conv=True,
                 mr_scale=1.0,
                 use_explicit_mr_residual=False,
                 use_adaptive_module_gates=False,
                 gate_mr_init=0.5,
                 gate_a2_init=0.2,
                 gate_assoc_init=0.2,
                 gate_aux_init=0.2,
                 gate_aux_min=0.05,
                 gate_reg_weight=0.0,
                 print_module_gates=True,
                 use_global_response_knn=False,
                 global_knn_min_bank_size=512,
                 global_knn_eval_use_train_bank=True,
                 global_knn_update_mode='raw',
                 global_knn_alpha=0.8,
                 global_knn_beta=0.2,
                 use_drug_response_prototype=False,
                 drug_prototype_loss_weight=0.1,
                 drug_prototype_logit_weight=0.2,
                 drug_prototype_temperature=0.2,
                 use_drug_logit_calibration=False,
                 drug_logit_calibration_weight=1.0,
                 drug_logit_calibration_reg_weight=1e-4,
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if pretrained is not None:
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        self.task = task
        self.num_classes = num_classes
        self.fusion_type = fusion_type
        self.cross_attn_residual_scale = float(cross_attn_residual_scale)
        self.use_response_aware_knn = use_response_aware_knn
        self.response_aware_mode = response_aware_mode
        self.response_aware_beta = (
            response_knn_beta if response_aware_beta is None
            else response_aware_beta)
        self.response_aware_edge_gate_init = float(
            response_aware_edge_gate_init)
        self.use_association_graph = use_association_graph
        self.use_enhanced_drug_encoder = use_enhanced_drug_encoder
        self.use_enhanced_drug_mlp = use_enhanced_drug_mlp
        self.use_enhanced_fusion = use_enhanced_fusion
        self.enhanced_fusion_type = fusion_type
        if use_enhanced_fusion and fusion_type == 'bidirectional_gated':
            self.fusion_type = 'cross_attention'
        elif use_enhanced_fusion and fusion_type != 'original':
            self.fusion_type = fusion_type
        self.assoc_fusion_type = assoc_fusion_type
        self.assoc_mask_current_edges = assoc_mask_current_edges
        self.assoc_resistant_edge_weight = assoc_resistant_edge_weight
        self.assoc_sensitive_edge_weight = assoc_sensitive_edge_weight
        self.use_dual_relation_head = use_dual_relation_head
        self.relation_scorer_type = relation_scorer_type
        self.relation_logit_weight = relation_logit_weight
        self.use_learnable_relation_gate = use_learnable_relation_gate
        self.use_matrix_recon_loss = use_matrix_recon_loss
        self.matrix_recon_loss_weight = matrix_recon_loss_weight
        self.matrix_recon_num_pos = matrix_recon_num_pos
        self.matrix_recon_num_neg = matrix_recon_num_neg
        self.matrix_recon_sampler = matrix_recon_sampler
        self.matrix_recon_pos_weight = matrix_recon_pos_weight
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.asym_gamma_pos = asym_gamma_pos
        self.asym_gamma_neg = asym_gamma_neg
        self.asym_clip = asym_clip
        self.asym_alpha_pos = asym_alpha_pos
        self.asym_alpha_neg = asym_alpha_neg
        self.use_response_contrastive_loss = use_response_contrastive_loss
        self.contrastive_loss_weight = contrastive_loss_weight
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_dim = contrastive_dim
        self.contrastive_use_drug = contrastive_use_drug
        self.contrastive_drug_fallback = contrastive_drug_fallback
        self.contrastive_pos_anchor_weight = contrastive_pos_anchor_weight
        self.contrastive_neg_anchor_weight = contrastive_neg_anchor_weight
        self.use_response_triplet_loss = use_response_triplet_loss
        self.triplet_loss_weight = triplet_loss_weight
        self.triplet_margin = triplet_margin
        self.triplet_use_drug = triplet_use_drug
        self.triplet_drug_fallback = triplet_drug_fallback
        self.triplet_pos_anchor_only = triplet_pos_anchor_only
        self.use_moli_triplet = use_moli_triplet
        self.moli_triplet_weight = moli_triplet_weight
        self.moli_triplet_margin = moli_triplet_margin
        self.moli_triplet_scope = moli_triplet_scope
        self.moli_triplet_distance = moli_triplet_distance
        self.use_max_relative_conv = use_max_relative_conv
        self.mr_scale = float(mr_scale)
        self.use_explicit_mr_residual = use_explicit_mr_residual
        self.use_adaptive_module_gates = use_adaptive_module_gates
        self.gate_mr_init = float(gate_mr_init)
        self.gate_a2_init = float(gate_a2_init)
        self.gate_assoc_init = float(gate_assoc_init)
        self.gate_aux_init = float(gate_aux_init)
        self.gate_aux_min = float(gate_aux_min)
        self.gate_reg_weight = float(gate_reg_weight)
        self.print_module_gates = print_module_gates
        self._last_gate_a2_grad_norm = None
        self._gate_debug_print_count = 0
        self.use_global_response_knn = use_global_response_knn
        self.global_knn_min_bank_size = int(global_knn_min_bank_size)
        self.global_knn_eval_use_train_bank = global_knn_eval_use_train_bank
        self.global_knn_update_mode = global_knn_update_mode
        self.global_knn_alpha = global_knn_alpha
        self.global_knn_beta = global_knn_beta
        self.use_drug_response_prototype = use_drug_response_prototype
        self.drug_prototype_loss_weight = drug_prototype_loss_weight
        self.drug_prototype_logit_weight = drug_prototype_logit_weight
        self.drug_prototype_temperature = drug_prototype_temperature
        self.use_drug_logit_calibration = use_drug_logit_calibration
        self.drug_logit_calibration_weight = drug_logit_calibration_weight
        self.drug_logit_calibration_reg_weight = (
            drug_logit_calibration_reg_weight)
        if loss_type not in ('ce', 'focal', 'asymmetric_focal'):
            raise ValueError(
                'loss_type must be one of "ce", "focal", '
                f'"asymmetric_focal", got {loss_type}.')
        if moli_triplet_scope != 'same_drug':
            raise ValueError(
                'moli_triplet_scope currently supports only "same_drug", '
                f'got {moli_triplet_scope}.')
        if moli_triplet_distance not in ('cosine', 'normalized_euclidean'):
            raise ValueError(
                'moli_triplet_distance must be "cosine" or '
                f'"normalized_euclidean", got {moli_triplet_distance}.')
        if global_knn_update_mode != 'raw':
            raise ValueError(
                'global_knn_update_mode currently supports only "raw", '
                f'got {global_knn_update_mode}.')
        if response_aware_mode not in ('hard_topk', 'edge_reweight'):
            raise ValueError(
                'response_aware_mode must be "hard_topk" or '
                f'"edge_reweight", got {response_aware_mode}.')
        self._init_adaptive_module_gates()
        if use_global_response_knn and (assoc_num_cells <= 0
                                        or assoc_num_drugs <= 0):
            raise ValueError(
                'use_global_response_knn=True needs positive '
                'assoc_num_cells and assoc_num_drugs for train memory bank.')
        if (use_dual_relation_head or use_matrix_recon_loss
                ) and not use_association_graph:
            raise ValueError(
                'Dual relation head and matrix reconstruction need '
                'use_association_graph=True.')
        if relation_scorer_type not in ('mlp', 'dot'):
            raise ValueError(
                f'Unsupported relation_scorer_type: {relation_scorer_type}')
        if class_weight is None:
            self.class_weight = None
        else:
            self.register_buffer(
                'class_weight',
                torch.tensor(class_weight, dtype=torch.float32))

        self.expression_encoder = OmicsBranch(
            expression_dim, expr_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=expr_group_sizes,
            use_response_aware_knn=use_response_aware_knn,
            response_knn_alpha=response_knn_alpha,
            response_knn_beta=response_knn_beta,
            response_aware_mode=response_aware_mode,
            response_aware_beta=response_aware_beta,
            response_aware_edge_gate_init=response_aware_edge_gate_init,
            use_global_response_knn=use_global_response_knn,
            global_knn_alpha=global_knn_alpha,
            global_knn_beta=global_knn_beta,
            use_max_relative_conv=use_max_relative_conv,
            mr_scale=mr_scale,
            use_explicit_mr_residual=use_explicit_mr_residual)
        self.methylation_encoder = OmicsBranch(
            methylation_dim, meth_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=meth_group_sizes,
            use_response_aware_knn=use_response_aware_knn,
            response_knn_alpha=response_knn_alpha,
            response_knn_beta=response_knn_beta,
            response_aware_mode=response_aware_mode,
            response_aware_beta=response_aware_beta,
            response_aware_edge_gate_init=response_aware_edge_gate_init,
            use_global_response_knn=use_global_response_knn,
            global_knn_alpha=global_knn_alpha,
            global_knn_beta=global_knn_beta,
            use_max_relative_conv=use_max_relative_conv,
            mr_scale=mr_scale,
            use_explicit_mr_residual=use_explicit_mr_residual)
        self.mutation_encoder = OmicsBranch(
            mutation_dim, mut_groups, k, omics_hidden_dim, omics_out_dim,
            dropout, group_sizes=mut_group_sizes,
            use_response_aware_knn=use_response_aware_knn,
            response_knn_alpha=response_knn_alpha,
            response_knn_beta=response_knn_beta,
            response_aware_mode=response_aware_mode,
            response_aware_beta=response_aware_beta,
            response_aware_edge_gate_init=response_aware_edge_gate_init,
            use_global_response_knn=use_global_response_knn,
            global_knn_alpha=global_knn_alpha,
            global_knn_beta=global_knn_beta,
            use_max_relative_conv=use_max_relative_conv,
            mr_scale=mr_scale,
            use_explicit_mr_residual=use_explicit_mr_residual)
        self.drug_encoder_type = drug_encoder_type
        if use_enhanced_drug_encoder and drug_encoder_type == 'gin_gat':
            self.drug_encoder = EnhancedDrugGraphEncoder(
                node_dim=drug_node_dim,
                hidden_dim=drug_hidden_dim,
                out_dim=drug_out_dim,
                num_layers=drug_num_layers,
                dropout=drug_dropout,
                readout=drug_readout)
            self.drug_vector_encoder = nn.Sequential(
                nn.Linear(drug_dim, drug_hidden_dim),
                nn.LayerNorm(drug_hidden_dim),
                nn.GELU(),
                nn.Dropout(drug_dropout),
                nn.Linear(drug_hidden_dim, drug_out_dim),
                nn.GELU(),
            )
        elif drug_encoder_type in ('gcn', 'original'):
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

        if use_enhanced_drug_mlp:
            self.drug_vector_encoder = EnhancedDrugMLPEncoder(
                in_dim=drug_dim,
                hidden_dim=enhanced_drug_mlp_hidden,
                out_dim=drug_out_dim,
                num_layers=enhanced_drug_mlp_layers,
                dropout=enhanced_drug_mlp_dropout,
                norm=enhanced_drug_mlp_norm,
                residual=enhanced_drug_mlp_residual)

        self.residual_base_fusion = None
        if self.fusion_type == 'concat':
            fusion_dim = omics_out_dim * 3 + drug_out_dim
            self.fusion = None
        elif self.fusion_type in ('cross_attention', 'residual_cross_attention'):
            if omics_out_dim != drug_out_dim:
                raise ValueError(
                    f'{self.fusion_type} fusion needs omics_out_dim and '
                    'drug_out_dim to be equal.')
            self.fusion = PathwayGuidedCrossAttentionFusion(
                embed_dim=drug_out_dim,
                fusion_hidden_dim=fusion_hidden_dim,
                dropout=dropout)
            if self.fusion_type == 'residual_cross_attention':
                self.residual_base_fusion = nn.Sequential(
                    nn.Linear(omics_out_dim * 3 + drug_out_dim,
                              fusion_hidden_dim),
                    nn.LayerNorm(fusion_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            fusion_dim = fusion_hidden_dim
        else:
            raise ValueError(f'Unsupported fusion_type: {fusion_type}')
        if use_enhanced_fusion:
            if self.enhanced_fusion_type != 'bidirectional_gated':
                raise ValueError(
                    'use_enhanced_fusion=True currently supports only '
                    "fusion_type='bidirectional_gated'.")
            if self.fusion_type != 'cross_attention':
                raise ValueError(
                    'bidirectional_gated fusion enhances the original '
                    'cross-attention fused representation.')
            self.enhanced_omics_project = nn.Sequential(
                nn.Linear(omics_out_dim * 3, fusion_hidden_dim),
                nn.LayerNorm(fusion_hidden_dim),
                nn.GELU(),
                nn.Dropout(fusion_dropout),
            )
            self.enhanced_fusion = BidirectionalGatedFusion(
                embed_dim=fusion_hidden_dim,
                hidden_dim=fusion_hidden_dim,
                dropout=fusion_dropout)
            fusion_dim = fusion_hidden_dim
        else:
            self.enhanced_omics_project = None
            self.enhanced_fusion = None

        output_dim = num_classes if task == 'classification' else 1
        if use_association_graph:
            if assoc_fusion_type != 'concat':
                raise ValueError(
                    f'Unsupported assoc_fusion_type: {assoc_fusion_type}')
            self.association_encoder = AssociationGraphEncoder(
                num_cells=assoc_num_cells,
                num_drugs=assoc_num_drugs,
                hidden_dim=assoc_hidden_dim,
                num_layers=assoc_num_layers,
                dropout=assoc_dropout,
                resistant_edge_weight=assoc_resistant_edge_weight,
                sensitive_edge_weight=assoc_sensitive_edge_weight)
            self.assoc_project = nn.Sequential(
                nn.Linear(assoc_hidden_dim * 2, assoc_hidden_dim),
                nn.LayerNorm(assoc_hidden_dim),
                nn.GELU(),
                nn.Dropout(assoc_dropout),
            )
            predictor_dim = fusion_dim + assoc_hidden_dim
        else:
            self.association_encoder = None
            self.assoc_project = None
            predictor_dim = fusion_dim
        if use_association_graph and (
                use_dual_relation_head or use_matrix_recon_loss):
            if relation_scorer_type == 'mlp':
                self.relation_scorer = nn.Sequential(
                    nn.Linear(assoc_hidden_dim * 4, assoc_hidden_dim),
                    nn.LayerNorm(assoc_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(assoc_dropout),
                    nn.Linear(assoc_hidden_dim, 1),
                )
            else:
                self.relation_scorer = None
            init = min(max(float(relation_logit_init), 1e-6), 1.0 - 1e-6)
            self.relation_logit_gate = nn.Parameter(
                torch.tensor(math.log(init / (1.0 - init)),
                             dtype=torch.float32))
        else:
            self.relation_scorer = None
            self.relation_logit_gate = None
        self.predictor = nn.Sequential(
            nn.Linear(predictor_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, output_dim),
        )
        if (use_response_contrastive_loss or use_response_triplet_loss
                or use_drug_response_prototype):
            self.response_projector = nn.Sequential(
                nn.Linear(fusion_dim, fusion_hidden_dim),
                nn.LayerNorm(fusion_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden_dim, contrastive_dim),
            )
        else:
            self.response_projector = None
        if use_drug_response_prototype:
            if assoc_num_drugs <= 0:
                raise ValueError(
                    'use_drug_response_prototype=True needs assoc_num_drugs.')
            self.drug_response_prototypes = nn.Parameter(
                torch.empty(assoc_num_drugs, num_classes, contrastive_dim))
            self.global_response_prototypes = nn.Parameter(
                torch.empty(num_classes, contrastive_dim))
            nn.init.normal_(self.drug_response_prototypes, std=0.02)
            nn.init.normal_(self.global_response_prototypes, std=0.02)
        else:
            self.drug_response_prototypes = None
            self.global_response_prototypes = None
        if use_drug_logit_calibration:
            if assoc_num_drugs <= 0:
                raise ValueError(
                    'use_drug_logit_calibration=True needs assoc_num_drugs.')
            self.drug_logit_bias = nn.Embedding(assoc_num_drugs, 1)
            nn.init.zeros_(self.drug_logit_bias.weight)
        else:
            self.drug_logit_bias = None
        if use_global_response_knn:
            self.register_buffer(
                'expression_memory_bank',
                torch.zeros(assoc_num_cells, expression_dim))
            self.register_buffer(
                'methylation_memory_bank',
                torch.zeros(assoc_num_cells, methylation_dim))
            self.register_buffer(
                'mutation_memory_bank',
                torch.zeros(assoc_num_cells, mutation_dim))
            self.register_buffer(
                'response_memory_bank',
                torch.zeros(assoc_num_cells, assoc_num_drugs))
            self.register_buffer(
                'global_knn_valid_mask',
                torch.zeros(assoc_num_cells, dtype=torch.bool))
        else:
            self.expression_memory_bank = None
            self.methylation_memory_bank = None
            self.mutation_memory_bank = None
            self.response_memory_bank = None
            self.global_knn_valid_mask = None

    @staticmethod
    def _gate_logit(prob):
        prob = min(max(float(prob), 1e-6), 1.0 - 1e-6)
        return math.log(prob / (1.0 - prob))

    @staticmethod
    def _bounded_gate_logit(prob, min_value):
        prob = float(prob)
        min_value = float(min_value)
        if not (0.0 <= min_value < prob < 1.0):
            raise ValueError(
                'bounded gate init must satisfy 0 <= min < init < 1, '
                f'got min={min_value}, init={prob}.')
        normalized = (prob - min_value) / (1.0 - min_value)
        normalized = min(max(normalized, 1e-6), 1.0 - 1e-6)
        return math.log(normalized / (1.0 - normalized))

    def _init_adaptive_module_gates(self):
        if not self.use_adaptive_module_gates:
            self.gate_mr_logit = None
            self.gate_a2_logit = None
            self.gate_assoc_logit = None
            self.gate_aux_logit = None
            return
        for name, value in (
                ('gate_mr_init', self.gate_mr_init),
                ('gate_a2_init', self.gate_a2_init),
                ('gate_assoc_init', self.gate_assoc_init)):
            if not (0.0 < value < 1.0):
                raise ValueError(f'{name} must be in (0, 1), got {value}.')
        self.gate_mr_logit = nn.Parameter(
            torch.tensor(self._gate_logit(self.gate_mr_init),
                         dtype=torch.float32))
        self.gate_a2_logit = nn.Parameter(
            torch.tensor(self._gate_logit(self.gate_a2_init),
                         dtype=torch.float32))
        self.gate_assoc_logit = nn.Parameter(
            torch.tensor(self._gate_logit(self.gate_assoc_init),
                         dtype=torch.float32))
        self.gate_aux_logit = nn.Parameter(
            torch.tensor(
                self._bounded_gate_logit(
                    self.gate_aux_init, self.gate_aux_min),
                dtype=torch.float32))
        self.gate_a2_logit.register_hook(self._capture_gate_a2_grad)

    def _capture_gate_a2_grad(self, grad):
        self._last_gate_a2_grad_norm = float(grad.detach().norm().cpu())
        return grad

    def _gate_aux_value(self):
        if not self.use_adaptive_module_gates:
            return None
        return self.gate_aux_min + (
            1.0 - self.gate_aux_min) * torch.sigmoid(self.gate_aux_logit)

    def _module_gates(self):
        if not self.use_adaptive_module_gates:
            return dict(gate_mr=None, gate_a2=None, gate_assoc=None,
                        gate_aux=None)
        return dict(
            gate_mr=torch.sigmoid(self.gate_mr_logit),
            gate_a2=torch.sigmoid(self.gate_a2_logit),
            gate_assoc=torch.sigmoid(self.gate_assoc_logit),
            gate_aux=self._gate_aux_value())

    def _module_gate_log_vars(self):
        gates = self._module_gates()
        log_vars = {
            name: value.detach()
            for name, value in gates.items()
            if value is not None
        }
        if self.use_adaptive_module_gates:
            grad_norm = (
                -1.0 if self._last_gate_a2_grad_norm is None
                else self._last_gate_a2_grad_norm)
            log_vars.update(
                gate_a2_logit_requires_grad=torch.tensor(
                    float(self.gate_a2_logit.requires_grad),
                    device=self.gate_a2_logit.device),
                gate_a2_grad_norm=torch.tensor(
                    float(grad_norm), device=self.gate_a2_logit.device),
                a2_knn_used=torch.tensor(
                    float(GroupMRBlock._a2_debug_used),
                    device=self.gate_a2_logit.device),
                a2_resp_abs_mean=torch.tensor(
                    float(GroupMRBlock._a2_debug_resp_abs_mean),
                    device=self.gate_a2_logit.device),
                a2_weight_std=torch.tensor(
                    float(GroupMRBlock._a2_debug_weight_std),
                    device=self.gate_a2_logit.device))
        return log_vars

    def _adaptive_gate_regularization(self):
        if (not self.use_adaptive_module_gates
                or self.gate_reg_weight <= 0.0):
            return None
        gates = self._module_gates()
        reg = (
            (gates['gate_mr'] - self.gate_mr_init).pow(2)
            + (gates['gate_a2'] - self.gate_a2_init).pow(2)
            + (gates['gate_assoc'] - self.gate_assoc_init).pow(2)
            + (gates['gate_aux'] - self.gate_aux_init).pow(2))
        return self.gate_reg_weight * reg

    def _update_global_knn_memory(self,
                                  expression,
                                  methylation,
                                  mutation,
                                  response_profile,
                                  cell_idx):
        if (not self.use_global_response_knn or not self.training
                or cell_idx is None or response_profile is None):
            return
        cell_idx = cell_idx.to(
            device=self.global_knn_valid_mask.device, dtype=torch.long).view(-1)
        valid = (
            (cell_idx >= 0)
            & (cell_idx < self.global_knn_valid_mask.numel()))
        if not valid.any():
            return
        valid_idx = cell_idx[valid]
        with torch.no_grad():
            self.expression_memory_bank[valid_idx] = (
                expression.detach()[valid].to(
                    device=self.expression_memory_bank.device,
                    dtype=self.expression_memory_bank.dtype))
            self.methylation_memory_bank[valid_idx] = (
                methylation.detach()[valid].to(
                    device=self.methylation_memory_bank.device,
                    dtype=self.methylation_memory_bank.dtype))
            self.mutation_memory_bank[valid_idx] = (
                mutation.detach()[valid].to(
                    device=self.mutation_memory_bank.device,
                    dtype=self.mutation_memory_bank.dtype))
            self.response_memory_bank[valid_idx] = (
                response_profile.detach()[valid].to(
                    device=self.response_memory_bank.device,
                    dtype=self.response_memory_bank.dtype))
            self.global_knn_valid_mask[valid_idx] = True

    def _get_global_knn_bank(self, reference_tensor):
        if (not self.use_global_response_knn
                or self.global_knn_valid_mask is None):
            return None
        if (not self.training
                and not self.global_knn_eval_use_train_bank):
            return None
        valid = self.global_knn_valid_mask
        valid_count = int(valid.sum().detach().cpu())
        if valid_count < int(self.global_knn_min_bank_size):
            return None
        device = reference_tensor.device
        dtype = reference_tensor.dtype
        bank_cell_idx = torch.nonzero(valid, as_tuple=False).view(-1)
        return dict(
            expression=self.expression_memory_bank[valid].to(
                device=device, dtype=dtype),
            methylation=self.methylation_memory_bank[valid].to(
                device=device, dtype=dtype),
            mutation=self.mutation_memory_bank[valid].to(
                device=device, dtype=dtype),
            response=self.response_memory_bank[valid].to(
                device=device, dtype=dtype),
            cell_idx=bank_cell_idx.to(device=device))

    def extract_feat(self,
                     expression,
                     methylation,
                     mutation,
                     drug,
                     drug_nodes=None,
                     drug_adj=None,
                     response_profile=None,
                     cell_idx=None,
                     global_knn_bank=None,
                     return_details=False,
                     **kwargs):
        details = {}
        gates = self._module_gates()
        max_relative_gate = gates['gate_mr']
        response_knn_gate = gates['gate_a2']
        bank_response = None
        bank_cell_idx = None
        expression_bank = None
        methylation_bank = None
        mutation_bank = None
        if global_knn_bank is not None:
            bank_response = global_knn_bank.get('response')
            bank_cell_idx = global_knn_bank.get('cell_idx')
            expression_bank = global_knn_bank.get('expression')
            methylation_bank = global_knn_bank.get('methylation')
            mutation_bank = global_knn_bank.get('mutation')
        if self.fusion_type in ('cross_attention', 'residual_cross_attention'):
            expression_feat, expression_tokens = self.expression_encoder(
                expression,
                return_tokens=True,
                response_profile=response_profile,
                bank_omics=expression_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
            methylation_feat, methylation_tokens = self.methylation_encoder(
                methylation,
                return_tokens=True,
                response_profile=response_profile,
                bank_omics=methylation_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
            mutation_feat, mutation_tokens = self.mutation_encoder(
                mutation,
                return_tokens=True,
                response_profile=response_profile,
                bank_omics=mutation_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
        else:
            expression_feat = self.expression_encoder(
                expression,
                response_profile=response_profile,
                bank_omics=expression_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
            methylation_feat = self.methylation_encoder(
                methylation,
                response_profile=response_profile,
                bank_omics=methylation_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
            mutation_feat = self.mutation_encoder(
                mutation,
                response_profile=response_profile,
                bank_omics=mutation_bank,
                bank_response=bank_response,
                cell_idx=cell_idx,
                bank_cell_idx=bank_cell_idx,
                max_relative_gate=max_relative_gate,
                response_knn_gate=response_knn_gate)
        if (self.drug_encoder_type in ('gcn', 'original')
                and drug_nodes is not None
                and drug_adj is not None):
            drug_feat = self.drug_encoder(drug_nodes, drug_adj)
        elif (self.use_enhanced_drug_encoder
              and self.drug_encoder_type == 'gin_gat'
              and drug_nodes is not None
              and drug_adj is not None):
            drug_feat = self.drug_encoder(drug_nodes, drug_adj)
        else:
            drug_feat = self.drug_vector_encoder(drug)
        details['drug_emb'] = drug_feat
        if self.fusion_type == 'concat':
            fused = torch.cat(
                [expression_feat, methylation_feat, mutation_feat, drug_feat],
                dim=1)
            details['original_fused'] = fused
            if return_details:
                return fused, details
            return fused

        omics_tokens = torch.cat(
            [expression_tokens, methylation_tokens, mutation_tokens], dim=1)
        cross_fused = self.fusion(omics_tokens, drug_feat)
        if self.fusion_type == 'residual_cross_attention':
            base_fused = self.residual_base_fusion(torch.cat(
                [expression_feat, methylation_feat, mutation_feat, drug_feat],
                dim=1))
            original_fused = (
                base_fused
                + self.cross_attn_residual_scale * cross_fused)
            details['base_fused'] = base_fused
            details['cross_attn_fused'] = cross_fused
            details['cross_attn_residual_scale'] = (
                self.cross_attn_residual_scale)
        else:
            original_fused = cross_fused
        details['original_fused'] = original_fused
        if self.use_enhanced_fusion:
            omics_emb = self.enhanced_omics_project(
                torch.cat([expression_feat, methylation_feat, mutation_feat],
                          dim=1))
            enhanced_fused, fusion_gate = self.enhanced_fusion(
                omics_emb, drug_feat, original_fused)
            details['omics_emb'] = omics_emb
            details['enhanced_fused'] = enhanced_fused
            details['fusion_gate'] = fusion_gate
            if return_details:
                return enhanced_fused, details
            return enhanced_fused
        if return_details:
            return original_fused, details
        return original_fused

    def fuse_association_graph(self,
                               feat,
                               assoc_edge_index=None,
                               assoc_edge_type=None,
                               cell_idx=None,
                               assoc_drug_idx=None,
                               return_details=False):
        if not self.use_association_graph:
            if return_details:
                return feat, {}
            return feat
        if (assoc_edge_index is None or assoc_edge_type is None
                or cell_idx is None or assoc_drug_idx is None):
            batch_size = feat.size(0)
            assoc_feat = feat.new_zeros(
                batch_size, self.assoc_project[0].out_features)
            assoc_info = {}
        else:
            assoc_output = self.association_encoder(
                edge_index=assoc_edge_index,
                edge_type=assoc_edge_type,
                cell_idx=cell_idx,
                drug_idx=assoc_drug_idx,
                mask_batch_edges=(self.training
                                  and self.assoc_mask_current_edges),
                return_all=return_details)
            if return_details:
                assoc_info = assoc_output
                cell_assoc = assoc_output['cell_assoc_emb']
                drug_assoc = assoc_output['drug_assoc_emb']
            else:
                assoc_info = {}
                cell_assoc, drug_assoc = assoc_output
            assoc_feat = self.assoc_project(
                torch.cat([cell_assoc, drug_assoc], dim=1))
        gate_assoc = self._module_gates()['gate_assoc']
        if gate_assoc is not None:
            assoc_feat = assoc_feat * gate_assoc.to(
                device=feat.device, dtype=feat.dtype)
        final_feat = torch.cat([feat, assoc_feat], dim=1)
        if (self.use_association_graph
                and not hasattr(self, '_assoc_final_debug_printed')):
            print(f'final logits input shape={tuple(final_feat.shape)}')
            self._assoc_final_debug_printed = True
        if return_details:
            return final_feat, assoc_info
        return final_feat

    def score_relation(self, cell_assoc_emb, drug_assoc_emb):
        if self.relation_scorer_type == 'dot':
            return (cell_assoc_emb * drug_assoc_emb).sum(dim=-1)
        relation_pair = torch.cat([
            cell_assoc_emb,
            drug_assoc_emb,
            cell_assoc_emb * drug_assoc_emb,
            torch.abs(cell_assoc_emb - drug_assoc_emb),
        ], dim=-1)
        return self.relation_scorer(relation_pair).squeeze(-1)

    def _relation_gate_value(self):
        if self.relation_logit_gate is None:
            return None
        return torch.sigmoid(self.relation_logit_gate)

    def _forward_logits(self,
                        expression,
                        methylation,
                        mutation,
                        drug,
                        drug_nodes=None,
                        drug_adj=None,
                        response_profile=None,
                        cell_idx=None,
                        assoc_drug_idx=None,
                        assoc_edge_index=None,
                        assoc_edge_type=None,
                        return_details=False,
                        **kwargs):
        GroupMRBlock._a2_debug_used = False
        GroupMRBlock._a2_debug_resp_abs_mean = 0.0
        GroupMRBlock._a2_debug_weight_std = 0.0
        need_feat_details = return_details or self.use_drug_response_prototype
        self._update_global_knn_memory(
            expression,
            methylation,
            mutation,
            response_profile,
            cell_idx)
        global_knn_bank = self._get_global_knn_bank(expression)
        feat_output = self.extract_feat(
            expression,
            methylation,
            mutation,
            drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj,
            response_profile=response_profile,
            cell_idx=cell_idx,
            global_knn_bank=global_knn_bank,
            return_details=need_feat_details)
        if need_feat_details:
            feat, feat_info = feat_output
        else:
            feat = feat_output
            feat_info = {}
        need_assoc_details = return_details or self.use_dual_relation_head or (
            self.training and self.use_matrix_recon_loss)
        if need_assoc_details:
            feat, assoc_info = self.fuse_association_graph(
                feat,
                assoc_edge_index=assoc_edge_index,
                assoc_edge_type=assoc_edge_type,
                cell_idx=cell_idx,
                assoc_drug_idx=assoc_drug_idx,
                return_details=True)
        else:
            feat = self.fuse_association_graph(
                feat,
                assoc_edge_index=assoc_edge_index,
                assoc_edge_type=assoc_edge_type,
                cell_idx=cell_idx,
                assoc_drug_idx=assoc_drug_idx)
            assoc_info = {}
        cls_logits = self.predictor(feat)
        assoc_logit = None
        final_logits = cls_logits
        prototype_logits = None
        if self.use_dual_relation_head and assoc_info:
            assoc_logit = self.score_relation(
                assoc_info['cell_assoc_emb'], assoc_info['drug_assoc_emb'])
            final_logits = cls_logits.clone()
            if self.use_learnable_relation_gate:
                relation_weight = self._relation_gate_value()
            else:
                relation_weight = cls_logits.new_tensor(
                    self.relation_logit_weight)
            relation_term = (relation_weight * assoc_logit).to(
                dtype=final_logits.dtype)
            gate_assoc = self._module_gates()['gate_assoc']
            if gate_assoc is not None:
                relation_term = relation_term * gate_assoc.to(
                    device=final_logits.device, dtype=final_logits.dtype)
            final_logits[:, 1] = final_logits[:, 1] + relation_term
        if self.use_drug_response_prototype:
            prototype_logits = self.compute_drug_prototype_logits(
                feat_info.get('enhanced_fused',
                              feat_info.get('original_fused', None)),
                assoc_drug_idx)
            if prototype_logits is not None:
                proto_term = (
                    float(self.drug_prototype_logit_weight)
                    * prototype_logits).to(dtype=final_logits.dtype)
                final_logits = final_logits + proto_term
        if self.use_drug_logit_calibration:
            drug_bias = self.compute_drug_logit_bias(
                assoc_drug_idx, final_logits)
            if drug_bias is not None:
                final_logits = final_logits.clone()
                final_logits[:, 1] = final_logits[:, 1] + drug_bias
        if return_details:
            return dict(
                final_logits=final_logits,
                cls_logits=cls_logits,
                assoc_logit=assoc_logit,
                prototype_logits=prototype_logits,
                drug_logit_bias=(
                    drug_bias if self.use_drug_logit_calibration else None),
                pair_feat=feat_info.get('enhanced_fused',
                                        feat_info.get('original_fused', None)),
                feat_info=feat_info,
                assoc_info=assoc_info)
        return final_logits

    def _sample_matrix_recon_edges(self, edge_index, edge_type):
        src = edge_index[0]
        dst = edge_index[1]
        is_cell_to_drug = (src < self.association_encoder.num_cells) & (
            dst >= self.association_encoder.num_cells)
        pos_index = torch.nonzero(
            is_cell_to_drug & (edge_type == 1), as_tuple=False).view(-1)
        neg_index = torch.nonzero(
            is_cell_to_drug & (edge_type == 0), as_tuple=False).view(-1)
        num_pos = min(int(self.matrix_recon_num_pos), int(pos_index.numel()))
        num_neg = min(int(self.matrix_recon_num_neg), int(neg_index.numel()))
        if num_pos > 0:
            pos_index = pos_index[
                torch.randperm(pos_index.numel(), device=edge_index.device)
                [:num_pos]]
        if num_neg > 0:
            neg_index = neg_index[
                torch.randperm(neg_index.numel(), device=edge_index.device)
                [:num_neg]]
        sampled = torch.cat([pos_index, neg_index], dim=0)
        if sampled.numel() > 0:
            sampled = sampled[
                torch.randperm(sampled.numel(), device=edge_index.device)]
        return sampled, num_pos, num_neg

    def compute_matrix_recon_loss(self, assoc_info):
        if not assoc_info:
            return None, {}
        edge_index = assoc_info['edge_index']
        edge_type = assoc_info['edge_type']
        sampled, num_pos, num_neg = self._sample_matrix_recon_edges(
            edge_index, edge_type)
        if sampled.numel() == 0:
            return None, dict(sampled_pos_edges=0, sampled_neg_edges=0)
        cell_index = edge_index[0, sampled]
        drug_index = edge_index[1, sampled] - self.association_encoder.num_cells
        cell_emb = assoc_info['all_cell_assoc_emb'][cell_index]
        drug_emb = assoc_info['all_drug_assoc_emb'][drug_index]
        recon_logit = self.score_relation(cell_emb, drug_emb)
        target = edge_type[sampled].to(dtype=recon_logit.dtype)
        pos_weight = None
        if self.matrix_recon_pos_weight is not None:
            pos_weight = recon_logit.new_tensor(self.matrix_recon_pos_weight)
        recon_loss = F.binary_cross_entropy_with_logits(
            recon_logit, target, pos_weight=pos_weight)
        details = dict(
            sampled_pos_edges=num_pos,
            sampled_neg_edges=num_neg,
            recon_logit=recon_logit,
            recon_target=target)
        return recon_loss, details

    def _alpha_from_config(self, labels, alpha, default_pos=1.0,
                           default_neg=1.0):
        if alpha is None:
            alpha_pos = labels.new_tensor(
                float(default_pos), dtype=torch.float32)
            alpha_neg = labels.new_tensor(
                float(default_neg), dtype=torch.float32)
        elif isinstance(alpha, (list, tuple)):
            if len(alpha) != 2:
                raise ValueError('focal_alpha sequence must contain 2 values.')
            alpha_neg = labels.new_tensor(float(alpha[0]), dtype=torch.float32)
            alpha_pos = labels.new_tensor(float(alpha[1]), dtype=torch.float32)
        else:
            alpha_pos = labels.new_tensor(float(alpha), dtype=torch.float32)
            alpha_neg = labels.new_tensor(1.0 - float(alpha),
                                          dtype=torch.float32)
        return torch.where(labels == 1, alpha_pos, alpha_neg)

    def _focal_loss(self, logits, labels, eps=1e-8):
        labels = labels.view(-1).long()
        prob = F.softmax(logits, dim=1)
        pt = prob.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(
            min=eps, max=1.0)
        alpha_t = self._alpha_from_config(labels, self.focal_alpha).to(
            device=logits.device, dtype=logits.dtype)
        loss = -alpha_t * ((1.0 - pt) ** float(self.focal_gamma)) * torch.log(pt)
        if self.class_weight is not None:
            weight = self.class_weight.to(device=logits.device,
                                          dtype=logits.dtype)
            loss = loss * weight[labels]
        return loss.mean()

    def _asymmetric_focal_loss(self, logits, labels, eps=1e-8):
        labels = labels.view(-1).long()
        prob = F.softmax(logits, dim=1)
        pt = prob.gather(1, labels.unsqueeze(1)).squeeze(1)
        if float(self.asym_clip) > 0:
            neg_mask = labels == 0
            pt = torch.where(
                neg_mask,
                (pt + float(self.asym_clip)).clamp(max=1.0),
                pt)
        pt = pt.clamp(min=eps, max=1.0)
        gamma_pos = labels.new_tensor(
            float(self.asym_gamma_pos), dtype=logits.dtype)
        gamma_neg = labels.new_tensor(
            float(self.asym_gamma_neg), dtype=logits.dtype)
        gamma_t = torch.where(labels == 1, gamma_pos, gamma_neg).to(
            device=logits.device, dtype=logits.dtype)
        alpha_t = self._alpha_from_config(
            labels,
            None,
            default_pos=self.asym_alpha_pos,
            default_neg=self.asym_alpha_neg).to(
                device=logits.device, dtype=logits.dtype)
        loss = -alpha_t * ((1.0 - pt) ** gamma_t) * torch.log(pt)
        if self.class_weight is not None:
            weight = self.class_weight.to(device=logits.device,
                                          dtype=logits.dtype)
            loss = loss * weight[labels]
        return loss.mean()

    def _classification_loss(self, logits, labels):
        labels = labels.view(-1).long()
        if self.loss_type == 'ce':
            return F.cross_entropy(logits, labels, weight=self.class_weight)
        if self.loss_type == 'focal':
            return self._focal_loss(logits, labels)
        return self._asymmetric_focal_loss(logits, labels)

    def _main_loss_log_name(self):
        if self.loss_type == 'ce':
            return 'main_ce'
        if self.loss_type == 'focal':
            return 'focal_loss'
        return 'afl_loss'

    def _project_response_feat(self, pair_feat):
        if pair_feat is None or self.response_projector is None:
            return None
        projected = self.response_projector(pair_feat)
        return F.normalize(projected, p=2, dim=1)

    def compute_drug_prototype_logits(self, pair_feat, drug_idx=None):
        z = self._project_response_feat(pair_feat)
        if z is None or self.drug_response_prototypes is None:
            return None
        num_classes = self.global_response_prototypes.size(0)
        prototypes = F.normalize(
            self.global_response_prototypes, p=2, dim=-1).unsqueeze(0).expand(
                z.size(0), num_classes, z.size(1)).clone()
        if drug_idx is not None:
            drug_idx = drug_idx.to(device=z.device, dtype=torch.long).view(-1)
            valid = (
                (drug_idx >= 0)
                & (drug_idx < self.drug_response_prototypes.size(0)))
            if valid.any():
                drug_proto = F.normalize(
                    self.drug_response_prototypes[drug_idx[valid]],
                    p=2,
                    dim=-1)
                prototypes[valid] = drug_proto
        temperature = max(float(self.drug_prototype_temperature), 1e-6)
        return torch.einsum('bd,bcd->bc', z, prototypes) / temperature

    def compute_drug_prototype_loss(self, pair_feat, labels, drug_idx=None):
        logits = self.compute_drug_prototype_logits(pair_feat, drug_idx)
        if logits is None:
            return None
        return F.cross_entropy(logits, labels.view(-1).long())

    def compute_drug_logit_bias(self, drug_idx, reference_logits):
        if self.drug_logit_bias is None or drug_idx is None:
            return None
        drug_idx = drug_idx.to(device=reference_logits.device,
                               dtype=torch.long).view(-1)
        bias = reference_logits.new_zeros(drug_idx.size(0))
        valid = (
            (drug_idx >= 0)
            & (drug_idx < self.drug_logit_bias.num_embeddings))
        if valid.any():
            raw_bias = self.drug_logit_bias(drug_idx[valid]).squeeze(-1)
            bias[valid] = (
                float(self.drug_logit_calibration_weight)
                * raw_bias.to(dtype=reference_logits.dtype))
        return bias

    def compute_drug_logit_calibration_reg(self):
        if self.drug_logit_bias is None:
            return None
        return self.drug_logit_bias.weight.pow(2).mean()

    def _build_pair_masks(self,
                          labels,
                          drug_idx=None,
                          same_label=True,
                          use_drug=True,
                          fallback=True):
        labels = labels.view(-1).long()
        batch_size = labels.numel()
        eye = torch.eye(batch_size, device=labels.device, dtype=torch.bool)
        if same_label:
            mask = labels[:, None].eq(labels[None, :])
        else:
            mask = labels[:, None].ne(labels[None, :])
        mask = mask & (~eye)
        if not use_drug or drug_idx is None:
            return mask
        drug_idx = drug_idx.view(-1).long()
        valid_drug = (drug_idx >= 0)
        same_drug = (
            drug_idx[:, None].eq(drug_idx[None, :])
            & valid_drug[:, None]
            & valid_drug[None, :])
        drug_mask = mask & same_drug
        if not fallback:
            return drug_mask
        has_drug_pair = drug_mask.any(dim=1, keepdim=True)
        return torch.where(has_drug_pair, drug_mask, mask)

    def compute_response_contrastive_loss(self, pair_feat, labels,
                                          drug_idx=None, eps=1e-8):
        z = self._project_response_feat(pair_feat)
        if z is None:
            return None, {}
        labels = labels.view(-1).long().to(z.device)
        if z.size(0) <= 1 or labels.unique().numel() <= 1:
            return None, dict(contrastive_anchors=0)
        if drug_idx is not None:
            drug_idx = drug_idx.to(z.device)
        positive_mask = self._build_pair_masks(
            labels,
            drug_idx=drug_idx,
            same_label=True,
            use_drug=self.contrastive_use_drug,
            fallback=self.contrastive_drug_fallback)
        valid_anchor = positive_mask.any(dim=1)
        if not valid_anchor.any():
            return None, dict(contrastive_anchors=0)

        temperature = max(float(self.contrastive_temperature), eps)
        logits = (z @ z.t()) / temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        self_mask = torch.eye(z.size(0), device=z.device, dtype=torch.bool)
        logits = logits.masked_fill(self_mask, -float('inf'))
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_count = positive_mask.sum(dim=1).clamp_min(1)
        positive_log_prob = torch.where(
            positive_mask,
            log_prob,
            torch.zeros_like(log_prob))
        mean_log_prob_pos = (
            positive_log_prob.sum(dim=1)
            / pos_count.to(dtype=z.dtype))
        anchor_weight = torch.where(
            labels == 1,
            z.new_tensor(float(self.contrastive_pos_anchor_weight)),
            z.new_tensor(float(self.contrastive_neg_anchor_weight)))
        anchor_weight = anchor_weight[valid_anchor]
        loss = -(anchor_weight * mean_log_prob_pos[valid_anchor]).sum()
        loss = loss / anchor_weight.sum().clamp_min(eps)
        return loss, dict(
            contrastive_anchors=int(valid_anchor.sum().detach().cpu()),
            contrastive_positive_anchors=int(
                ((labels == 1) & valid_anchor).sum().detach().cpu()))

    def compute_response_triplet_loss(self, pair_feat, labels, drug_idx=None):
        z = self._project_response_feat(pair_feat)
        if z is None:
            return None, {}
        labels = labels.view(-1).long().to(z.device)
        if z.size(0) <= 2 or labels.unique().numel() <= 1:
            return None, dict(triplet_anchors=0)
        if drug_idx is not None:
            drug_idx = drug_idx.to(z.device)
        positive_mask = self._build_pair_masks(
            labels,
            drug_idx=drug_idx,
            same_label=True,
            use_drug=self.triplet_use_drug,
            fallback=self.triplet_drug_fallback)
        negative_mask = self._build_pair_masks(
            labels,
            drug_idx=drug_idx,
            same_label=False,
            use_drug=self.triplet_use_drug,
            fallback=self.triplet_drug_fallback)
        valid_anchor = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        if self.triplet_pos_anchor_only:
            valid_anchor = valid_anchor & (labels == 1)
        if not valid_anchor.any():
            return None, dict(triplet_anchors=0)

        dist = 1.0 - (z @ z.t())
        pos_dist = dist.masked_fill(~positive_mask, -float('inf'))
        neg_dist = dist.masked_fill(~negative_mask, float('inf'))
        hardest_pos = pos_dist.max(dim=1).values
        hardest_neg = neg_dist.min(dim=1).values
        margin = z.new_tensor(float(self.triplet_margin))
        loss = F.relu(hardest_pos - hardest_neg + margin)
        loss = loss[valid_anchor].mean()
        return loss, dict(
            triplet_anchors=int(valid_anchor.sum().detach().cpu()),
            triplet_positive_anchors=int(
                ((labels == 1) & valid_anchor).sum().detach().cpu()))

    def compute_moli_triplet_loss(self, pair_feat, labels, drug_idx=None):
        if pair_feat is None:
            return None, {}
        labels = labels.view(-1).long().to(pair_feat.device)
        zero = pair_feat.sum() * 0.0
        if drug_idx is None or pair_feat.size(0) <= 2:
            return zero, dict(moli_triplet_anchors=0)

        drug_idx = drug_idx.to(device=pair_feat.device,
                               dtype=torch.long).view(-1)
        valid_drug = drug_idx >= 0
        positive = labels == 1
        negative = labels == 0
        if positive.sum() < 2 or negative.sum() < 1:
            return zero, dict(moli_triplet_anchors=0)

        z = F.normalize(pair_feat, p=2, dim=1)
        sim = z @ z.t()
        if self.moli_triplet_distance == 'cosine':
            dist = 1.0 - sim
        else:
            squared = (2.0 - 2.0 * sim).clamp_min(0.0)
            dist = torch.sqrt(squared + 1e-12)

        batch_size = labels.numel()
        eye = torch.eye(batch_size, device=labels.device, dtype=torch.bool)
        same_drug = (
            drug_idx[:, None].eq(drug_idx[None, :])
            & valid_drug[:, None]
            & valid_drug[None, :])
        anchor_mask = positive & valid_drug
        positive_mask = (
            same_drug
            & positive[:, None]
            & positive[None, :]
            & (~eye))
        negative_mask = (
            same_drug
            & positive[:, None]
            & negative[None, :])
        valid_anchor = (
            anchor_mask
            & positive_mask.any(dim=1)
            & negative_mask.any(dim=1))
        if not valid_anchor.any():
            return zero, dict(moli_triplet_anchors=0)

        positive_dist = dist.masked_fill(~positive_mask, -float('inf'))
        negative_dist = dist.masked_fill(~negative_mask, float('inf'))
        hardest_positive = positive_dist.max(dim=1).values
        hardest_negative = negative_dist.min(dim=1).values
        margin = pair_feat.new_tensor(float(self.moli_triplet_margin))
        triplet_values = F.relu(hardest_positive - hardest_negative + margin)
        loss = triplet_values[valid_anchor].mean()
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        return loss, dict(
            moli_triplet_anchors=int(valid_anchor.sum().detach().cpu()))

    def forward_train(self, expression, methylation, mutation, drug, gt_label,
                      drug_nodes=None, drug_adj=None, response_profile=None,
                      cell_idx=None, assoc_drug_idx=None,
                      assoc_edge_index=None, assoc_edge_type=None,
                      **kwargs):
        outputs = self._forward_logits(
            expression,
            methylation,
            mutation,
            drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj,
            response_profile=response_profile,
            cell_idx=cell_idx,
            assoc_drug_idx=assoc_drug_idx,
            assoc_edge_index=assoc_edge_index,
            assoc_edge_type=assoc_edge_type,
            return_details=(self.use_matrix_recon_loss
                            or self.use_dual_relation_head
                            or self.use_response_contrastive_loss
                            or self.use_response_triplet_loss
                            or self.use_moli_triplet
                            or self.use_drug_response_prototype))
        pred = outputs['final_logits'] if isinstance(outputs, dict) else outputs

        if self.task == 'classification':
            main_loss = self._classification_loss(pred, gt_label)
            total_loss = main_loss
            aux_gate = self._module_gates()['gate_aux']
            main_loss_name = self._main_loss_log_name()
            log_vars = {'loss': total_loss, main_loss_name: main_loss}
            if self.loss_type != 'ce':
                log_vars['main_loss'] = main_loss
            if self.use_matrix_recon_loss and isinstance(outputs, dict):
                recon_loss, _ = self.compute_matrix_recon_loss(
                    outputs['assoc_info'])
                if recon_loss is not None:
                    total_loss = total_loss + (
                        self.matrix_recon_loss_weight * recon_loss)
                    log_vars['loss'] = total_loss
                    log_vars['matrix_recon'] = recon_loss
            if (self.use_response_contrastive_loss
                    and isinstance(outputs, dict)):
                contrast_loss, contrast_details = (
                    self.compute_response_contrastive_loss(
                        outputs.get('pair_feat'),
                        gt_label,
                        drug_idx=assoc_drug_idx))
                if contrast_loss is not None:
                    contrast_weight = self.contrastive_loss_weight
                    if aux_gate is not None:
                        contrast_weight = contrast_weight * aux_gate.to(
                            device=contrast_loss.device,
                            dtype=contrast_loss.dtype)
                    total_loss = total_loss + (
                        contrast_weight * contrast_loss)
                    log_vars['loss'] = total_loss
                    log_vars['response_contrastive'] = contrast_loss
                    for key, value in contrast_details.items():
                        log_vars[key] = pred.new_tensor(float(value))
            if self.use_response_triplet_loss and isinstance(outputs, dict):
                triplet_loss, triplet_details = (
                    self.compute_response_triplet_loss(
                        outputs.get('pair_feat'),
                        gt_label,
                        drug_idx=assoc_drug_idx))
                if triplet_loss is not None:
                    triplet_weight = self.triplet_loss_weight
                    if aux_gate is not None:
                        triplet_weight = triplet_weight * aux_gate.to(
                            device=triplet_loss.device,
                            dtype=triplet_loss.dtype)
                    total_loss = total_loss + (
                        triplet_weight * triplet_loss)
                    log_vars['loss'] = total_loss
                    log_vars['response_triplet'] = triplet_loss
                    for key, value in triplet_details.items():
                        log_vars[key] = pred.new_tensor(float(value))
            if self.use_moli_triplet and isinstance(outputs, dict):
                moli_triplet, _ = self.compute_moli_triplet_loss(
                    outputs.get('pair_feat'),
                    gt_label,
                    drug_idx=assoc_drug_idx)
                if moli_triplet is not None:
                    moli_weight = self.moli_triplet_weight
                    if aux_gate is not None:
                        moli_weight = moli_weight * aux_gate.to(
                            device=moli_triplet.device,
                            dtype=moli_triplet.dtype)
                    total_loss = total_loss + (
                        moli_weight * moli_triplet)
                    log_vars['loss'] = total_loss
                    log_vars['moli_triplet'] = moli_triplet
            if (self.use_drug_response_prototype
                    and isinstance(outputs, dict)):
                prototype_loss = self.compute_drug_prototype_loss(
                    outputs.get('pair_feat'),
                    gt_label,
                    drug_idx=assoc_drug_idx)
                if prototype_loss is not None:
                    total_loss = total_loss + (
                        self.drug_prototype_loss_weight * prototype_loss)
                    log_vars['loss'] = total_loss
                    log_vars['drug_prototype'] = prototype_loss
            if self.use_drug_logit_calibration:
                bias_reg = self.compute_drug_logit_calibration_reg()
                if bias_reg is not None and float(
                        self.drug_logit_calibration_reg_weight) > 0:
                    total_loss = total_loss + (
                        self.drug_logit_calibration_reg_weight * bias_reg)
                    log_vars['loss'] = total_loss
                    log_vars['drug_logit_bias_reg'] = bias_reg
            gate_reg = self._adaptive_gate_regularization()
            if gate_reg is not None:
                total_loss = total_loss + gate_reg
                log_vars['loss'] = total_loss
                log_vars['gate_reg'] = gate_reg
            if self.use_adaptive_module_gates and self.print_module_gates:
                log_vars.update(self._module_gate_log_vars())
                if self._gate_debug_print_count < 5:
                    gates = self._module_gates()
                    grad_norm = (
                        -1.0 if self._last_gate_a2_grad_norm is None
                        else self._last_gate_a2_grad_norm)
                    print(
                        '[adaptive gates debug] '
                        f'gate_mr={float(gates["gate_mr"].detach()):.8f}, '
                        f'gate_a2={float(gates["gate_a2"].detach()):.8f}, '
                        f'gate_assoc={float(gates["gate_assoc"].detach()):.8f}, '
                        f'gate_aux={float(gates["gate_aux"].detach()):.8f}, '
                        'gate_a2_logit.requires_grad='
                        f'{self.gate_a2_logit.requires_grad}, '
                        f'prev_gate_a2_grad_norm={grad_norm:.8e}, '
                        f'a2_knn_used={GroupMRBlock._a2_debug_used}, '
                        'a2_resp_abs_mean='
                        f'{GroupMRBlock._a2_debug_resp_abs_mean:.8f}, '
                        f'a2_weight_std={GroupMRBlock._a2_debug_weight_std:.8f}')
                    self._gate_debug_print_count += 1
            return log_vars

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
                    response_profile=None,
                    cell_idx=None,
                    assoc_drug_idx=None,
                    assoc_edge_index=None,
                    assoc_edge_type=None,
                    **kwargs):
        pred = self._forward_logits(
            expression,
            methylation,
            mutation,
            drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj,
            response_profile=response_profile,
            cell_idx=cell_idx,
            assoc_drug_idx=assoc_drug_idx,
            assoc_edge_index=assoc_edge_index,
            assoc_edge_type=assoc_edge_type)
        if self.task == 'classification':
            return F.softmax(pred, dim=1).detach().cpu().numpy()
        return pred.view(-1).detach().cpu().numpy()

    def forward_debug(self, **data):
        feature_data = dict(data)
        feature_data.pop('gt_label', None)
        outputs = self._forward_logits(return_details=True, **feature_data)
        debug = dict(outputs)
        if self.task == 'classification' and 'gt_label' in data:
            main_loss = self._classification_loss(
                outputs['final_logits'], data['gt_label'])
            total_loss = main_loss
            debug['main_loss'] = main_loss
            debug[self._main_loss_log_name()] = main_loss
            if self.use_matrix_recon_loss:
                recon_loss, recon_details = self.compute_matrix_recon_loss(
                    outputs['assoc_info'])
                debug.update(recon_details)
                if recon_loss is not None:
                    total_loss = total_loss + (
                        self.matrix_recon_loss_weight * recon_loss)
                    debug['matrix_recon_loss'] = recon_loss
            if self.use_response_contrastive_loss:
                contrast_loss, contrast_details = (
                    self.compute_response_contrastive_loss(
                        outputs.get('pair_feat'),
                        data['gt_label'],
                        drug_idx=data.get('assoc_drug_idx')))
                debug.update(contrast_details)
                if contrast_loss is not None:
                    total_loss = total_loss + (
                        self.contrastive_loss_weight * contrast_loss)
                    debug['response_contrastive_loss'] = contrast_loss
            if self.use_response_triplet_loss:
                triplet_loss, triplet_details = (
                    self.compute_response_triplet_loss(
                        outputs.get('pair_feat'),
                        data['gt_label'],
                        drug_idx=data.get('assoc_drug_idx')))
                debug.update(triplet_details)
                if triplet_loss is not None:
                    total_loss = total_loss + (
                        self.triplet_loss_weight * triplet_loss)
                    debug['response_triplet_loss'] = triplet_loss
            if self.use_moli_triplet:
                moli_triplet, moli_details = self.compute_moli_triplet_loss(
                    outputs.get('pair_feat'),
                    data['gt_label'],
                    drug_idx=data.get('assoc_drug_idx'))
                debug.update(moli_details)
                if moli_triplet is not None:
                    total_loss = total_loss + (
                        self.moli_triplet_weight * moli_triplet)
                    debug['loss_moli_triplet'] = moli_triplet
            if self.use_drug_response_prototype:
                prototype_loss = self.compute_drug_prototype_loss(
                    outputs.get('pair_feat'),
                    data['gt_label'],
                    drug_idx=data.get('assoc_drug_idx'))
                if prototype_loss is not None:
                    total_loss = total_loss + (
                        self.drug_prototype_loss_weight * prototype_loss)
                    debug['drug_prototype_loss'] = prototype_loss
            if self.use_drug_logit_calibration:
                bias_reg = self.compute_drug_logit_calibration_reg()
                if bias_reg is not None and float(
                        self.drug_logit_calibration_reg_weight) > 0:
                    total_loss = total_loss + (
                        self.drug_logit_calibration_reg_weight * bias_reg)
                    debug['drug_logit_bias_reg'] = bias_reg
            debug['total_loss'] = total_loss
        if self.relation_logit_gate is not None:
            debug['relation_gate'] = self._relation_gate_value()
        assoc_info = outputs.get('assoc_info', {})
        feat_info = outputs.get('feat_info', {})
        debug.update(feat_info)
        if assoc_info:
            debug['all_cell_assoc_emb'] = assoc_info.get('all_cell_assoc_emb')
            debug['all_drug_assoc_emb'] = assoc_info.get('all_drug_assoc_emb')
        return debug

    def forward(self,
                expression,
                methylation,
                mutation,
                drug,
                drug_nodes=None,
                drug_adj=None,
                response_profile=None,
                cell_idx=None,
                assoc_drug_idx=None,
                assoc_edge_index=None,
                assoc_edge_type=None,
                gt_label=None,
                return_loss=True,
                **kwargs):
        return self._forward_auto_fp16(
            expression=expression,
            methylation=methylation,
            mutation=mutation,
            drug=drug,
            drug_nodes=drug_nodes,
            drug_adj=drug_adj,
            response_profile=response_profile,
            cell_idx=cell_idx,
            assoc_drug_idx=assoc_drug_idx,
            assoc_edge_index=assoc_edge_index,
            assoc_edge_type=assoc_edge_type,
            gt_label=gt_label,
            return_loss=return_loss,
            **kwargs)

    @auto_fp16(apply_to=('expression', 'methylation', 'mutation', 'drug',
                         'drug_nodes', 'drug_adj', 'response_profile'))
    def _forward_auto_fp16(self,
                           expression,
                           methylation,
                           mutation,
                           drug,
                           drug_nodes=None,
                           drug_adj=None,
                           response_profile=None,
                           cell_idx=None,
                           assoc_drug_idx=None,
                           assoc_edge_index=None,
                           assoc_edge_type=None,
                           gt_label=None,
                           return_loss=True,
                           **kwargs):
        if return_loss:
            return self.forward_train(expression, methylation, mutation, drug,
                                      gt_label, drug_nodes=drug_nodes,
                                      drug_adj=drug_adj,
                                      response_profile=response_profile,
                                      cell_idx=cell_idx,
                                      assoc_drug_idx=assoc_drug_idx,
                                      assoc_edge_index=assoc_edge_index,
                                      assoc_edge_type=assoc_edge_type,
                                      **kwargs)
        return self.simple_test(expression, methylation, mutation, drug,
                                drug_nodes=drug_nodes, drug_adj=drug_adj,
                                response_profile=response_profile,
                                cell_idx=cell_idx,
                                assoc_drug_idx=assoc_drug_idx,
                                assoc_edge_index=assoc_edge_index,
                                assoc_edge_type=assoc_edge_type,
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
