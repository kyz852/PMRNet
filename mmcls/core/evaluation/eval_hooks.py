# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp
import warnings

from mmcv.runner import Hook
from torch.utils.data import DataLoader


class EvalHook(Hook):
    """Evaluation hook.

    Args:
        dataloader (DataLoader): A PyTorch dataloader.
        interval (int): Evaluation interval (by epochs). Default: 1.
    """

    greater_keys = [
        'acc', 'accuracy', 'auc', 'aupr', 'f1', 'mcc', 'precision', 'recall',
        'mAP', 'CP', 'CR', 'CF1', 'OP', 'OR', 'OF1'
    ]
    less_keys = ['loss', 'mse', 'rmse']

    def __init__(self,
                 dataloader,
                 interval=1,
                 by_epoch=True,
                 save_best=None,
                 rule=None,
                 **eval_kwargs):
        warnings.warn(
            'DeprecationWarning: EvalHook and DistEvalHook in mmcls will be '
            'deprecated, please install mmcv through master branch.')
        if not isinstance(dataloader, DataLoader):
            raise TypeError('dataloader must be a pytorch DataLoader, but got'
                            f' {type(dataloader)}')
        self.dataloader = dataloader
        self.interval = interval
        self.eval_kwargs = eval_kwargs
        self.by_epoch = by_epoch
        self.save_best = save_best
        self.rule = rule
        self.best_score = None
        self.best_ckpt_path = None
        self.key_indicator = None
        self.compare_func = None

    def after_train_epoch(self, runner):
        if not self.by_epoch or not self.every_n_epochs(runner, self.interval):
            return
        from mmcls.apis import single_gpu_test
        results = single_gpu_test(runner.model, self.dataloader, show=False)
        self.evaluate(runner, results)

    def after_train_iter(self, runner):
        if self.by_epoch or not self.every_n_iters(runner, self.interval):
            return
        from mmcls.apis import single_gpu_test
        runner.log_buffer.clear()
        results = single_gpu_test(runner.model, self.dataloader, show=False)
        self.evaluate(runner, results)

    def evaluate(self, runner, results):
        eval_res = self.dataloader.dataset.evaluate(
            results, logger=runner.logger, **self.eval_kwargs)
        for name, val in eval_res.items():
            if name.startswith('balanced_'):
                continue
            runner.log_buffer.output[name] = val
        runner.log_buffer.ready = True
        self._save_best_checkpoint(runner, eval_res)

    def _init_best_rule(self, eval_res):
        if self.save_best is None:
            return
        if self.save_best == 'auto':
            if not eval_res:
                raise ValueError('Cannot infer save_best metric from empty '
                                 'evaluation results.')
            self.key_indicator = next(iter(eval_res))
        else:
            self.key_indicator = self.save_best
        if self.key_indicator not in eval_res:
            raise KeyError(
                f'save_best={self.key_indicator} is not in evaluation results: '
                f'{list(eval_res.keys())}')

        rule = self.rule
        if rule is None:
            key = self.key_indicator.lower()
            if any(name.lower() in key for name in self.greater_keys):
                rule = 'greater'
            elif any(name.lower() in key for name in self.less_keys):
                rule = 'less'
            else:
                raise ValueError(
                    f'Cannot infer rule for save_best={self.key_indicator}. '
                    'Please set evaluation.rule to "greater" or "less".')
        if rule not in ('greater', 'less'):
            raise ValueError(f'rule must be "greater" or "less", got {rule}')
        self.rule = rule
        self.compare_func = (lambda current, best: current > best
                             ) if rule == 'greater' else (
                                 lambda current, best: current < best)

    def _save_best_checkpoint(self, runner, eval_res):
        if self.save_best is None:
            return
        if self.key_indicator is None:
            self._init_best_rule(eval_res)

        current_score = eval_res[self.key_indicator]
        if self.best_score is not None and not self.compare_func(
                current_score, self.best_score):
            return

        self.best_score = current_score
        if self.best_ckpt_path and osp.isfile(self.best_ckpt_path):
            os.remove(self.best_ckpt_path)

        filename = f'best_{self.key_indicator}.pth'
        runner.save_checkpoint(
            runner.work_dir,
            filename_tmpl=filename,
            save_optimizer=False,
            create_symlink=False)
        self.best_ckpt_path = osp.join(runner.work_dir, filename)
        runner.logger.info(
            f'Now best checkpoint is saved as {filename}. '
            f'Best {self.key_indicator}: {self.best_score:.6f}')


class DistEvalHook(EvalHook):
    """Distributed evaluation hook.

    Args:
        dataloader (DataLoader): A PyTorch dataloader.
        interval (int): Evaluation interval (by epochs). Default: 1.
        tmpdir (str, optional): Temporary directory to save the results of all
            processes. Default: None.
        gpu_collect (bool): Whether to use gpu or cpu to collect results.
            Default: False.
    """

    def __init__(self,
                 dataloader,
                 interval=1,
                 gpu_collect=False,
                 by_epoch=True,
                 save_best=None,
                 rule=None,
                 **eval_kwargs):
        warnings.warn(
            'DeprecationWarning: EvalHook and DistEvalHook in mmcls will be '
            'deprecated, please install mmcv through master branch.')
        if not isinstance(dataloader, DataLoader):
            raise TypeError('dataloader must be a pytorch DataLoader, but got '
                            f'{type(dataloader)}')
        self.dataloader = dataloader
        self.interval = interval
        self.gpu_collect = gpu_collect
        self.by_epoch = by_epoch
        self.eval_kwargs = eval_kwargs
        self.save_best = save_best
        self.rule = rule
        self.best_score = None
        self.best_ckpt_path = None
        self.key_indicator = None
        self.compare_func = None

    def after_train_epoch(self, runner):
        if not self.by_epoch or not self.every_n_epochs(runner, self.interval):
            return
        from mmcls.apis import multi_gpu_test
        results = multi_gpu_test(
            runner.model,
            self.dataloader,
            tmpdir=osp.join(runner.work_dir, '.eval_hook'),
            gpu_collect=self.gpu_collect)
        if runner.rank == 0:
            print('\n')
            self.evaluate(runner, results)

    def after_train_iter(self, runner):
        if self.by_epoch or not self.every_n_iters(runner, self.interval):
            return
        from mmcls.apis import multi_gpu_test
        runner.log_buffer.clear()
        results = multi_gpu_test(
            runner.model,
            self.dataloader,
            tmpdir=osp.join(runner.work_dir, '.eval_hook'),
            gpu_collect=self.gpu_collect)
        if runner.rank == 0:
            print('\n')
            self.evaluate(runner, results)
