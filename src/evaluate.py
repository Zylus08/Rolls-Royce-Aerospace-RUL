import torch
import numpy as np
from sklearn.metrics import mean_squared_error

def evaluate_model(model, test_loader):

    model.eval()

    preds=[]
    targets=[]

    with torch.no_grad():

        for xb,yb in test_loader:

            out = model(xb).squeeze()

            preds.extend(out.numpy())
            targets.extend(yb.numpy())

    preds = np.array(preds)
    targets = np.array(targets)

    rmse = mean_squared_error(
        targets,
        preds,
        squared=False
    )

    return rmse, preds, targets