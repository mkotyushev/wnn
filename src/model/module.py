import torch
import lightning.pytorch as pl
from typing import Optional, Dict, Any, Literal
from lightning.pytorch.cli import instantiate_class
from lightning.pytorch.utilities import grad_norm
from torchmetrics import R2Score

from src.utils.utils import make_ss_mask, masked_loss, masked_mae, state_norm
from src.model.stt import STTransformer
from src.data.constants import N_SENSORS, NEED_PRED_START, DIV


class STTLitModule(pl.LightningModule):
    """
    LightningModule wrapper around STTransformer.
    Model is instantiated lazily in setup() once DataModule reveals N (#sensors) and C (#channels).
    """
    def __init__(
        self,

        window: int = 128,

        # STT backbone
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        dropout: float = 0.1,

        # SSL masking
        mask_ratio: float = 0.15,
        block_len: int = 12,
        loss_type: str = "huber",   # "huber" or "mse"

        # Optimizer
        optimizer_init: Optional[Dict[str, Any]] = None,
        lr_scheduler_init: Optional[Dict[str, Any]] = None,
        pl_lrs_cfg: Optional[Dict[str, Any]] = None,

        # Logging
        log_norm_verbose: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model: Optional[STTransformer] = None
        self.metric = R2Score(multioutput='raw_values')

    def setup(self, stage: Optional[str] = None):
        self.model = STTransformer(
            d_model=self.hparams.d_model,
            n_heads=self.hparams.n_heads,
            n_layers=self.hparams.n_layers,
            dropout=self.hparams.dropout,
        )

        # allow Lightning to infer params for logging
        self.example_input_array = (
            torch.zeros(16, self.hparams.window, N_SENSORS),  # x
            None
        )

    def forward(self, x: torch.Tensor, input_mask: torch.BoolTensor = None) -> torch.Tensor:
        assert self.model is not None, "Model not initialized yet."
        return self.model(x / DIV, input_mask) * DIV
    
    def _step(self, batch, batch_idx):
        x = batch['data']  # [B, T, N]

        # Spatio-temporal masked input modeling
        input_mask = make_ss_mask(x, mask_ratio=self.hparams.mask_ratio, mode="mixed", block_len=self.hparams.block_len)
        y_stm_hat = self(x, input_mask=input_mask)  # [B, T, N]
        loss_stm = masked_loss(y_stm_hat, x, mask=input_mask, loss_type=self.hparams.loss_type)

        # Metrics
        with torch.no_grad():
            mae_stm_nv = masked_mae(y_stm_hat, x, input_mask)
            mae_stm_v = masked_mae(y_stm_hat, x, ~input_mask)
        
        # Temporal causal input modeling, no input_mask is provided, temporally causal attention is used
        y_tc_hat = self(x, input_mask=None)  # [B, T + 1, N]
        loss_tc = masked_loss(y_tc_hat[:, :-1, :], x, mask=None, loss_type=self.hparams.loss_type)

        return y_stm_hat, y_tc_hat, loss_stm, loss_tc, mae_stm_nv, mae_stm_v

    def training_step(self, batch, batch_idx):
        *_, loss_stm, loss_tc, mae_stm_nv, mae_stm_v = self._step(batch, batch_idx)
        loss = loss_stm + loss_tc

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss_stm", loss_stm, on_step=True, on_epoch=True, prog_bar=False)
        self.log("train/loss_tc", loss_tc, on_step=True, on_epoch=True, prog_bar=False)
        self.log("train/mae_stm_nv",  mae_stm_nv,  on_step=True, on_epoch=True, prog_bar=False)
        self.log("train/mae_stm_v",  mae_stm_v,  on_step=True, on_epoch=True, prog_bar=False)

        return loss

    def validation_step(self, batch, batch_idx):
        _, y_tc_hat, loss_stm, loss_tc, mae_stm_nv, mae_stm_v = self._step(batch, batch_idx)
        loss = loss_stm + loss_tc

        # R^2 score for temporal causal prediction
        with torch.no_grad():
            x = batch['data']  # [B, T, N]
            y_tc_hat = y_tc_hat[:, :-1, :]  # [B, T, N]

            # Only evaluate according to NEED_PRED_START
            y_tc = x[:, NEED_PRED_START:, :]
            y_tc_hat = y_tc_hat[:, NEED_PRED_START:, :]

            y_tc = y_tc.reshape(-1, N_SENSORS)
            y_tc_hat = y_tc_hat.reshape(-1, N_SENSORS)

            self.metric.update(y_tc_hat, y_tc)

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss_stm", loss_stm, on_step=False, on_epoch=True, prog_bar=False)
        self.log("val/loss_tc", loss_tc, on_step=False, on_epoch=True, prog_bar=False)
        self.log("val/mae_stm_nv",  mae_stm_nv, on_step=False, on_epoch=True, prog_bar=False)
        self.log("val/mae_stm_v",  mae_stm_v, on_step=False, on_epoch=True, prog_bar=False)

        return loss
    
    def on_validation_epoch_end(self):
        r2 = self.metric.compute().mean().item()
        self.log("val/r2", r2, prog_bar=True)
        self.metric.reset()
    
    def build_parameter_groups(self):
        """Get parameter groups for optimizer."""
        grouped_parameters = [
            {
                'params': self.parameters(), 
                'lr': self.hparams.optimizer_init['init_args']['lr']
            }
        ]
        return grouped_parameters

    def configure_optimizer(self):
        optimizer = instantiate_class(args=self.build_parameter_groups(), init=self.hparams.optimizer_init)
        return optimizer

    def configure_lr_scheduler(self, optimizer):
        # Convert milestones from total persents to steps
        # for PiecewiceFactorsLRScheduler
        if (
            'PiecewiceFactorsLRScheduler' in self.hparams.lr_scheduler_init['class_path'] and
            self.hparams.pl_lrs_cfg['interval'] == 'step'
        ):
            total_steps = len(self.trainer.fit_loop._data_source.dataloader()) * self.trainer.max_epochs
            grad_accum_steps = self.trainer.accumulate_grad_batches
            self.hparams.lr_scheduler_init['init_args']['milestones'] = [
                int(milestone * total_steps / grad_accum_steps) 
                for milestone in self.hparams.lr_scheduler_init['init_args']['milestones']
            ]
        
        scheduler = instantiate_class(args=optimizer, init=self.hparams.lr_scheduler_init)
        scheduler = {
            "scheduler": scheduler,
            **self.hparams.pl_lrs_cfg,
        }

        return scheduler

    def configure_optimizers(self):
        optimizer = self.configure_optimizer()
        if self.hparams.lr_scheduler_init is None:
            return optimizer

        scheduler = self.configure_lr_scheduler(optimizer)

        return [optimizer], [scheduler]

    def on_before_optimizer_step(self, optimizer):
        """Log gradient norms."""
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self, norm_type=2)
        if self.hparams.log_norm_verbose:
            self.log_dict(norms)
        else:
            if 'grad_2.0_norm_total' in norms:
                self.log('grad_2.0_norm_total', norms['grad_2.0_norm_total'])

        norms = state_norm(self, norm_type=2)
        if self.hparams.log_norm_verbose:
            self.log_dict(norms)
        else:
            if 'state_2.0_norm_total' in norms:
                self.log('state_2.0_norm_total', norms['state_2.0_norm_total'])