



import torch.nn as nn
from torch import Tensor
from torch.nn.utils import clip_grad

from mmcv.runner.hooks.hook import HOOKS
from mmcv.runner.hooks.optimizer import Fp16OptimizerHook




@HOOKS.register_module()
class CustomFp16OptimizerHook(Fp16OptimizerHook):
    def __init__(
        self,
        *args,
        grad_clip_dict=None,
        **kwargs
    ):
        super(CustomFp16OptimizerHook, self).__init__(*args, **kwargs)
        self.grad_clip_dict = grad_clip_dict

    def clip_grads_(self, params, grad_clip):
        params = list(
            filter(lambda p: p.requires_grad and p.grad is not None, params))
        if len(params) > 0:
            return clip_grad.clip_grad_norm_(params, **grad_clip)

    def after_train_iter(self, runner) -> None:
        """Backward optimization steps for Mixed Precision Training. For
        dynamic loss scaling, please refer to
        https://pytorch.org/docs/stable/amp.html#torch.cuda.amp.GradScaler.

        1. Scale the loss by a scale factor.
        2. Backward the loss to obtain the gradients.
        3. Unscale the optimizer’s gradient tensors.
        4. Call optimizer.step() and update scale factor.
        5. Save loss_scaler state_dict for resume purpose.
        """
        # clear grads of last iteration
        runner.model.zero_grad()
        runner.optimizer.zero_grad()

        self.loss_scaler.scale(runner.outputs['loss']).backward()
        self.loss_scaler.unscale_(runner.optimizer)
        # grad clip

        if self.grad_clip_dict is not None:
            model = runner.model
            if hasattr(model, 'module'):
                model = model.module

            norm_values = []
            for n, m in runner.model.named_children():
                if n in self.grad_clip_dict:
                    normv = self.clip_grads_(m.parameters(), self.grad_clip_dict[n])
                else:
                    normv = self.clip_grads_(m.parameters(), self.grad_clip)
                if normv is not None:
                    norm_values.append(normv)
            if len(norm_values) > 0:
                grad_norm = sum(norm_values) / len(norm_values)
                runner.log_buffer.update({'grad_norm': float(grad_norm)},
                                            runner.outputs['num_samples'])

        # backward and update scaler
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)

        # save state_dict of loss_scaler
        runner.meta.setdefault(
            'fp16', {})['loss_scaler'] = self.loss_scaler.state_dict()
