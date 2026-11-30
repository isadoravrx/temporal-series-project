import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')

from src.input import input
import config
from src.model import generics, hybrid_system_exp, grid_search_exp, custom_bagging
from src.model.timesfm_regressor import TimesFMRegressor
from src.metrics import metrics
import numpy as np
import pandas as pd



# ---------------------------------------------------------------------------
# ERF com ensemble de TimesFM (Random Patches), seguindo o protocolo do artigo:
#   (a) ARIMA (stepwise, Hyndman) modela a série e gera os resíduos
#   (b) ensemble de TimesFM prevê os resíduos
#   (c) previsão final = ARIMA + ensemble (soma)  -> hybrid_system_exp.Additive
#
# Grid do artigo (Tabela 4):
#   m  : 10, 20, 50, 100
#   bs : 40%, 60%, 80%   (max_samples)
#   fs : 40%, 60%, 80%   (max_features)
#   agregação: mean, median
# 30 execuções por série; seleção pelo menor RMSE médio na validação.
# ---------------------------------------------------------------------------

experiment_id = 'windspeed'   # troque pelas séries do artigo (airlines, river, ibm, ...)
normalize = True
force = False
model_exec = 30           

experiment_params = {
    'linear_model_name': '1arima',
    "lag_size": None,         
    'diff_kpss': False,
    'horizon': 1              # one-step-ahead
}

for agg_type in ['mean', 'median']:
    for n_estimators in [10, 20, 50, 100]:

        model = custom_bagging.CustomBaggingRegressor(n_jobs=1, agg_type=agg_type)
        model_name = f'atimesfm{agg_type}{n_estimators}'

        model_parameters = {
         
            'estimator': [
                TimesFMRegressor(output='point',  n_recent=None),
                TimesFMRegressor(output='point',  n_recent=8),
                TimesFMRegressor(output='point',  n_recent=12),
                TimesFMRegressor(output='median', n_recent=None),
                TimesFMRegressor(output='median', n_recent=8),
                TimesFMRegressor(output='median', n_recent=12),
            ],
            'n_estimators': [n_estimators],   # m
            'max_features': [0.4, 0.6, 0.8],  # fs (Random Subspace)
            'max_samples': [0.4, 0.6, 0.8],   # bs (Bagging)
        }

        grid_search_exp.grid_seach_multiple_bases(
            hybrid_system_exp.Additive, model, normalize, model_parameters,
            experiment_params, model_exec, model_name, experiment_id, force=force
        )