import pandas as pd
import lightning.pytorch as pl
from pathlib import Path
from typing import Optional
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold

from src.data.dataset import WnnDataset
from src.data.constants import N_T


def _sanity_checks(df: pd.DataFrame):
    assert df['step_in_seq'].min() == 0
    assert df['step_in_seq'].max() == 999
    assert df['step_in_seq'].nunique() == 1000
    vc = df['seq_ix'].value_counts()
    assert vc.min() == vc.max() == 1000
    vc = df['step_in_seq'].value_counts()
    assert vc.min() == vc.max() == df['seq_ix'].nunique()


class WnnDataModule(pl.LightningDataModule):
    def __init__(
        self,
        input_filepath: str,
        window: int = 128,
        stride: int = 64,
        batch_size: int = 8,
        num_workers: int = 4,
        n_folds: int = 5,
        fold_idx: int = 0,
        data_random_state: int = 42,
    ):
        super().__init__()
        input_filepath = Path(input_filepath)
        assert input_filepath.exists(), f"Not found: {input_filepath}"
        self.save_hyperparameters()

    def setup(self, stage: Optional[str] = None):
        # seq_ix -- index of the sequence in the dataset
        # step_in_seq -- index inside the sequence
        # need_prediction -- whether this step needs to be predicted
        # 0
        # ...
        # N - 1 = 31

        # The dataset is sorted by seq_ix, step_in_seq
        # each sequence has 1000 steps
        df: pd.DataFrame = pd.read_parquet(self.hparams.input_filepath)
        df = df.sort_values(by=['seq_ix', 'step_in_seq']).reset_index(drop=True)
        _sanity_checks(df)

        # Split to train/val by KFold on seq_ix
        kfold = KFold(n_splits=self.hparams.n_folds, shuffle=True, random_state=self.hparams.data_random_state)
        seq_ixs = df['seq_ix'].unique()
        folds = list(kfold.split(X=seq_ixs, groups=seq_ixs))
        train_seqs = seq_ixs[folds[self.hparams.fold_idx][0]]
        val_seqs = seq_ixs[folds[self.hparams.fold_idx][1]]

        df_train = df[df['seq_ix'].isin(train_seqs)].reset_index(drop=True)
        df_val = df[df['seq_ix'].isin(val_seqs)].reset_index(drop=True)

        _sanity_checks(df_train)
        _sanity_checks(df_val)

        # Convert to numpy arrays
        feature_cols = [f'{i}' for i in range(32)]
        data_train = df_train[feature_cols].values  # (num_seqs * 1000, 32)
        data_val = df_val[feature_cols].values  # (num_seqs * 1000, 32)

        data_train = data_train.reshape((-1, 1000, len(feature_cols)))  # (num_seqs, 1000, 32)
        data_val = data_val.reshape((-1, 1000, len(feature_cols)))  # (num_seqs, 1000, 32)

        # Create datasets
        self._train_ds = WnnDataset(data=data_train, window=self.hparams.window, stride=self.hparams.stride)
        self._val_ds = WnnDataset(data=data_val, window=N_T, stride=1)  # full windows for val

    def train_dataloader(self):
        return DataLoader(
            self._train_ds,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self._val_ds,
            batch_size=8,  # to fit in GPU memory
            shuffle=False,
            drop_last=False,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=self.hparams.num_workers > 0,
        )
