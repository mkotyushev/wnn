import numpy as np
from torch.utils.data import Dataset


class WnnDataset(Dataset):
    def __init__(self, data: np.ndarray, window: int = 128, stride: int = 64):
        """
        data: (S, T, N) -- num sequences, num steps, num features
        
        Note: we drop the last window if it is smaller than window size.
        """
        self.data = data
        self.window = window
        self.stride = stride

        # Build indices for __getitem__
        T = data.shape[1]
        self.indices = []
        for seq_ix in range(data.shape[0]):
            for start_index in range(0, T, stride):
                end_index = start_index + window
                if end_index > T:
                    continue
                self.indices.append((seq_ix, start_index, end_index))
        
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        seq_ix, start_index, end_index = self.indices[idx]
        window_data = self.data[seq_ix, start_index:end_index, :]
        return {
            'data': window_data.astype(np.float32),  # (window, N)
            'seq_ix': seq_ix,
            'start_index': start_index,
            'end_index': end_index,
        }
