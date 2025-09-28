import os
import sys
import json
import torch
import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Add project root folder to path for importing utils
sys.path.append(f"{CURRENT_DIR}/../..")


from src.model.stt import STTransformer


class PredictionModel:
    """
    Simple model that predicts the next value as a moving average
    of all previous values in the current sequence.
    """

    def __init__(self):
        ckpt = torch.load('ckpt.pth', weights_only=False)
        state_dict = ckpt['state_dict']
        hparams = ckpt['hyper_parameters']
        self.model = STTransformer(
            d_model=hparams['d_model'],
            n_heads=hparams['n_heads'],
            n_layers=hparams['n_layers'],
            dropout=hparams['dropout']
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.current_seq_ix = None
        self.sequence_history = []

    def predict(self, data_point) -> np.ndarray:
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.sequence_history = []

        self.sequence_history.append(data_point.state.copy())

        if not data_point.need_prediction:
            return None
        
        window = self.sequence_history
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)  # (1, T, N)
        with torch.no_grad():
            y_hat = self.model(x).detach()  # (1, T + 1, N)
        return y_hat[0, -1, :].numpy()  # (N,)
