from src.data_loader import load_FD001
from src.preprocessing import preprocess_data
from src.sequence_generator import create_sequences
from src.model import LSTM
from src.model import BiLSTM
from src.model import CNN_BiLSTM
from src.train import train_model
import os
import torch
import numpy as np
import json

train_df, test_df = load_FD001()

train_df, test_df, features = preprocess_data(
    train_df,
    test_df
)

X_train, y_train = create_sequences(
    train_df,
    features
)

X_test, y_test = create_sequences(
    test_df,
    features
)

model = LSTM(
    input_dim=len(features)
)

model = BiLSTM(
    input_dim=len(features)
)

model = CNN_BiLSTM(
    input_dim=len(features)
)

model = train_model(
    model,
    X_train,
    y_train
)

def save_experiment(
    model,
    preds,
    metrics,
    name
):

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    torch.save(
        model.state_dict(),
        f"models/{name}.pt"
    )

    np.save(
        f"results/{name}_predictions.npy",
        preds
    )

    with open(
        f"results/{name}_metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print(f"Experiment {name} saved!")

from src.evaluate import evaluate_model
from torch.utils.data import DataLoader, TensorDataset

test_dataset = TensorDataset(
    torch.tensor(X_test).float(),
    torch.tensor(y_test).float()
)
test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

rmse, preds, y_true = evaluate_model(
    model,
    test_loader
)

print("Test RMSE:", rmse)

import torch
import numpy as np
import json
import os

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/cnn_bilstm.pt"
)

np.save(
    "results/cnn_bilstm_preds.npy",
    preds
)

metrics = {
    "model": "CNN_BiLSTM",
    "RMSE": float(rmse),
    "epochs": 20,
    "window": 30,
    "features": 17
}

with open(
    "results/cnn_bilstm_metrics.json",
    "w"
) as f:

    json.dump(metrics,f,indent=4)