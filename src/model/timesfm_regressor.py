

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
import torch
import timesfm

_TFM_CACHE = {}


def _get_timesfm(max_context, max_horizon, flip_invariance, continuous_quantile_head, normalize_inputs):
    key = (max_context, max_horizon, flip_invariance, continuous_quantile_head, normalize_inputs)
    if key not in _TFM_CACHE:
        

        torch.set_float32_matmul_precision("high")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch"
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                normalize_inputs=normalize_inputs,
                use_continuous_quantile_head=continuous_quantile_head,
                force_flip_invariance=flip_invariance,
                infer_is_positive=False,  # resíduos podem ser negativos
                fix_quantile_crossing=True,
            )
        )
        _TFM_CACHE[key] = model
    return _TFM_CACHE[key]


class TimesFMRegressor(BaseEstimator, RegressorMixin):
    """Previsão 1-passo-à frente dos resíduos usando TimesFM (zero-shot).

    X : (n_amostras, n_lags)  janelas de lags dos resíduos (E_{t-1}, E_{t-2}, ...)
    y : alvo (não utilizado em modo zero-shot)
    """

    def __init__(
        self,
        max_context=512,
        max_horizon=128,
        flip_invariance=True,
        horizon=1,
        continuous_quantile_head=True,
        normalize_inputs=True,
        output='point',  # 'point' ou 'median'
        n_recent=None,  # None = todos os lags; 8, 12, ... = apenas os mais recentes
        lags_most_recent_first=True,  # confira a ordem das colunas no seu input.py
        batch_size=256,
    ):
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.flip_invariance = flip_invariance
        self.horizon = horizon
        self.continuous_quantile_head = continuous_quantile_head
        self.normalize_inputs = normalize_inputs
        self.output = output
        self.n_recent = n_recent
        self.lags_most_recent_first = lags_most_recent_first
        self.batch_size = batch_size

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        return self


    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.lags_most_recent_first:
            X = X[:, ::-1]  # TimesFM espera ordem cronológica 
        if self.n_recent is not None:
            X = X[:, -self.n_recent:]

        model = _get_timesfm(
            self.max_context,
            self.max_horizon,
            self.flip_invariance,
            self.continuous_quantile_head,
            self.normalize_inputs
        )

        preds = []
        for i in range(0, len(X), self.batch_size):
            batch = [row for row in X[i : i + self.batch_size]]
            point_forecast, quantile_forecast = model.forecast(
                horizon=self.horizon, inputs=batch
            )
            h = self.horizon - 1  # índice do passo desejado
            if self.output == "median":
                # quantile_forecast: (batch, horizonte, 10); índice 0 = média,
                # 1..9 = decis 0.1..0.9 -> índice 5 = mediana 
                preds.append(np.asarray(quantile_forecast)[:, h, 5])
            else:
                preds.append(np.asarray(point_forecast)[:, h])
        return np.concatenate(preds)
