import os
import sys
import torch
import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Add project root folder to path for importing utils
sys.path.append(f"{CURRENT_DIR}/../..")


from src.model.stt import STTransformer
from src.utils.utils import DataPoint, ScorerStepByStep


class PredictionModel:
    """
    Simple model that predicts the next value as a moving average
    of all previous values in the current sequence.
    """

    def __init__(self):
        ckpt = torch.load('model.ckpt', weights_only=False)
        state_dict = ckpt['state_dict']
        state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        hparams = ckpt['hyper_parameters']
        self.window_size = 63
        # self.window_size = hparams['window']
        self.model = STTransformer(
            d_model=hparams['d_model'],
            n_heads=hparams['n_heads'],
            n_layers=hparams['n_layers'],
            dropout=hparams['dropout']
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.model.compile()

        self.current_seq_ix = None
        self.sequence_history = []

    def predict(self, data_point: DataPoint) -> np.ndarray:
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.sequence_history = []

        self.sequence_history.append(data_point.state.copy())

        if not data_point.need_prediction:
            return None
        
        window = np.array(self.sequence_history[-self.window_size:])
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)  # (1, T, N)
        with torch.no_grad():
            y_hat = self.model(x).detach()  # (1, T + 1, N)
        return y_hat[0, -1, :].numpy()  # (N,)


if __name__ == "__main__":
    # Check existence of test file
    test_file = "data/competition_package/datasets/train.parquet"

    # Create and test our model
    model = PredictionModel()

    # Load data into scorer
    scorer = ScorerStepByStep(test_file)

    print("Testing simple model with moving average...")
    print(f"Feature dimensionality: {scorer.dim}")
    print(f"Number of rows in dataset: {len(scorer.dataset)}")

    # Evaluate our solution
    results = scorer.score(model)

    print("\nResults:")
    print(f"Mean R² across all features: {results['mean_r2']:.6f}")
    print("\nR² for first 5 features:")
    for i in range(min(5, len(scorer.features))):
        feature = scorer.features[i]
        print(f"  {feature}: {results[feature]:.6f}")

    print(f"\nTotal features: {len(scorer.features)}")

    print("\n" + "=" * 60)
    print("Try submitting an archive with solution.py file")
    print("to test the solution submission mechanism!")
    print("=" * 60)
