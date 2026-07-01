import numpy as np
import torch
from torch.utils.data import Sampler, WeightedRandomSampler

from mmcls.datasets import SAMPLERS


@SAMPLERS.register_module()
class WeightedClassSampler(Sampler):
    """Weighted replacement sampler matching HCLGT class balancing.

    HCLGT-DRP computes class weights as ``1 / class_sample_count`` and then
    samples ``len(train_dataset)`` items with replacement.  The absolute scale
    of the weights does not affect ``WeightedRandomSampler``, but keeping this
    formula makes the protocol audit easier to compare with the source code.
    """

    def __init__(self,
                 dataset,
                 num_replicas=None,
                 rank=None,
                 shuffle=True,
                 round_up=True,
                 replacement=True,
                 num_samples=None,
                 label_attr='sample_labels'):
        labels = np.asarray(getattr(dataset, label_attr)).astype(np.int64)
        if labels.size == 0:
            raise ValueError('WeightedClassSampler received an empty dataset.')
        classes, counts = np.unique(labels, return_counts=True)
        class_weight = {
            int(cls): 1.0 / float(count)
            for cls, count in zip(classes, counts)
        }
        sample_weights = np.asarray(
            [class_weight[int(label)] for label in labels], dtype=np.float64)
        self.num_samples = int(num_samples or len(labels))
        self.sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=self.num_samples,
            replacement=replacement)

    def __iter__(self):
        return iter(self.sampler)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        return None
