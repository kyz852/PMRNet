import os
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd


PATHWAY_COLUMNS = ('pathway', 'Pathway', 'term', 'Term', 'name', 'Name')
GENE_COLUMNS = ('gene', 'Gene', 'genes', 'Genes', 'symbol', 'Symbol')
ENTREZ_COLUMNS = ('entrez_id', 'EntrezID', 'ENTREZID', 'GeneID', 'gene_id')
SYMBOL_COLUMNS = ('symbol', 'Symbol', 'gene', 'Gene', 'gene_symbol')
ALIAS_COLUMNS = ('aliases', 'Aliases', 'Synonyms', 'synonyms')


def parse_gene(feature_name, omics_type):
    feature_name = str(feature_name)
    if omics_type == 'expression':
        return feature_name
    if omics_type in ('cna', 'copy_number', 'cnv'):
        return feature_name.split('_')[0].split(':')[0].split('.')[0]
    if omics_type == 'methylation':
        return feature_name.split('_')[0]
    if omics_type == 'mutation':
        return feature_name.split(':')[0].split('.')[0]
    return feature_name


def aggregate_to_gene(table, omics_type):
    """Aggregate site-level features to gene-level features when needed."""
    if omics_type == 'expression':
        return table

    genes = [parse_gene(col, omics_type) for col in table.columns]
    grouped = table.T.groupby(genes, sort=False)
    if omics_type == 'mutation':
        return grouped.max().T
    if omics_type in ('cna', 'copy_number', 'cnv'):
        return grouped.mean().T
    return grouped.mean().T


def _pick_column(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    return None


def load_gene_id_map(gene_id_map_file=None):
    if not gene_id_map_file:
        return {}
    if not os.path.exists(gene_id_map_file):
        raise FileNotFoundError(f'gene_id_map_file not found: {gene_id_map_file}')

    table = pd.read_csv(gene_id_map_file)
    entrez_col = _pick_column(table.columns, ENTREZ_COLUMNS)
    symbol_col = _pick_column(table.columns, SYMBOL_COLUMNS)
    alias_col = _pick_column(table.columns, ALIAS_COLUMNS)
    if entrez_col is None or symbol_col is None:
        raise ValueError(
            'gene_id_map_file must contain Entrez and symbol columns. '
            f'Current columns: {list(table.columns)}')

    gene_map = {}
    for _, row in table.iterrows():
        symbol = str(row[symbol_col]).strip()
        entrez = str(row[entrez_col]).strip()
        if not symbol or symbol == 'nan' or not entrez or entrez == 'nan':
            continue
        canonical = symbol.upper()
        gene_map[entrez.upper()] = canonical
        gene_map[canonical] = canonical
        if alias_col is not None and pd.notna(row[alias_col]):
            aliases = str(row[alias_col]).replace('|', ',').split(',')
            for alias in aliases:
                alias = alias.strip()
                if alias and alias != '-':
                    gene_map[alias.upper()] = canonical
    return gene_map


def normalize_gene_id(gene, gene_id_map=None):
    key = str(gene).strip().upper()
    if gene_id_map and key in gene_id_map:
        return gene_id_map[key]
    return key


def load_pathway_gene_map(pathway_file, gene_id_map_file=None):
    if not pathway_file or not os.path.exists(pathway_file):
        return None

    gene_id_map = load_gene_id_map(gene_id_map_file)
    table = pd.read_csv(pathway_file)
    pathway_col = _pick_column(table.columns, PATHWAY_COLUMNS)
    gene_col = _pick_column(table.columns, GENE_COLUMNS)
    if pathway_col is None or gene_col is None:
        raise ValueError(
            'pathway_file must contain pathway and gene columns. '
            f'Current columns: {list(table.columns)}')

    pathway_to_genes = OrderedDict()
    for _, row in table[[pathway_col, gene_col]].dropna().iterrows():
        pathway = str(row[pathway_col])
        genes = str(row[gene_col]).replace(';', ',').replace('|', ',').split(',')
        pathway_to_genes.setdefault(pathway, [])
        pathway_to_genes[pathway].extend(
            normalize_gene_id(g, gene_id_map) for g in genes if g.strip())
    return pathway_to_genes


def build_equal_groups(num_features, num_groups):
    num_groups = max(1, min(int(num_groups), int(num_features)))
    base = num_features // num_groups
    remainder = num_features % num_groups
    return [base + (1 if group_id < remainder else 0)
            for group_id in range(num_groups)]


def reorder_by_pathway(table,
                       omics_type,
                       pathway_file=None,
                       gene_id_map_file=None,
                       fallback_groups=8,
                       max_pathway_groups=None,
                       require_pathway=False):
    """Reorder columns so pathway genes are contiguous and return group sizes."""
    gene_id_map = load_gene_id_map(gene_id_map_file)
    pathway_to_genes = load_pathway_gene_map(pathway_file, gene_id_map_file)
    if pathway_to_genes is None:
        if require_pathway:
            raise FileNotFoundError(
                'Pathway grouping is required, but pathway_file was not '
                f'found: {pathway_file}')
        return table, build_equal_groups(table.shape[1], fallback_groups)

    feature_to_index = {
        normalize_gene_id(col, gene_id_map): idx
        for idx, col in enumerate(table.columns)
    }
    feature_name_by_key = {
        normalize_gene_id(col, gene_id_map): col
        for col in table.columns
    }
    pathway_groups = []
    for pathway, genes in pathway_to_genes.items():
        cols = []
        seen = set()
        for gene in genes:
            gene_key = normalize_gene_id(gene, gene_id_map)
            if gene_key in feature_to_index and gene_key not in seen:
                cols.append(feature_name_by_key[gene_key])
                seen.add(gene_key)
        if cols:
            pathway_groups.append((pathway, cols))

    if require_pathway and not pathway_groups:
        raise ValueError(
            'Pathway grouping is required, but no pathway genes matched '
            f'{omics_type} feature columns. Check pathway_file={pathway_file} '
            'and feature gene naming.')

    if max_pathway_groups is not None:
        max_pathway_groups = int(max_pathway_groups)
        if max_pathway_groups > 0:
            pathway_groups = sorted(
                pathway_groups,
                key=lambda item: (-len(item[1]), item[0]))[:max_pathway_groups]
        else:
            pathway_groups = []

    used = set()
    groups = []
    ordered_columns = []

    for _, genes in pathway_groups:
        cols = []
        for gene in genes:
            gene_key = normalize_gene_id(gene, gene_id_map)
            if gene_key in feature_to_index and gene_key not in used:
                cols.append(gene)
                used.add(gene_key)
        if cols:
            groups.append(len(cols))
            ordered_columns.extend(cols)

    remaining = [
        col for col in table.columns
        if normalize_gene_id(col, gene_id_map) not in used
    ]
    if remaining:
        ordered_columns.extend(remaining)
        groups.extend(build_equal_groups(len(remaining), max(1, fallback_groups)))

    return table.loc[:, ordered_columns], groups


def preprocess_omics_table(table, omics_type, pathway_file=None,
                           gene_id_map_file=None,
                           fallback_groups=8, max_pathway_groups=None,
                           require_pathway=False):
    gene_table = aggregate_to_gene(table, omics_type)
    return reorder_by_pathway(
        gene_table,
        omics_type=omics_type,
        pathway_file=pathway_file,
        gene_id_map_file=gene_id_map_file,
        fallback_groups=fallback_groups,
        max_pathway_groups=max_pathway_groups,
        require_pathway=require_pathway)
