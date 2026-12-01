"""
experiment-timesfm.py

ERF com ensemble de TimesFM no lugar do ensemble de MLPs/SVRs:
  (a) ARIMA (auto_arima stepwise, Hyndman) modela a série; 
      -> scripts/run-arima-tsdl.py (rodar antes)
  (b) ensemble de m TimesFM gerado por Random Patches prevê E_t a partir dos lags de E_t
  (c) previsão final = ARIMA + agregação (média ou mediana) do ensemble  -> hybrid_system_exp.Additive

Protocolo do artigo :
  - 12 séries do TSDL, split treino/validação/teste e nº de lags da Tabela 2 (tsdl_config.py);
  - previsão 1 passo à frente, métrica RMSE;
  - grid search da Tabela 4 (m, fs, agregação e configuração do membro), cada combinação
    executada 30 vezes; escolhe-se a de menor RMSE médio na validação;
  - a combinação escolhida é executada 30 vezes e avaliada no teste.


Uso (na raiz do projeto, depois de run-arima-tsdl.py):
    .venv/bin/python scripts/experiment-timesfm.py                     # 12 séries
    .venv/bin/python scripts/experiment-timesfm.py --series airlines lynx
    .venv/bin/python scripts/experiment-timesfm.py --smoke             # teste rápido
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import src.tsdl_config
from src.model import grid_search_exp, hybrid_system_exp
from src.model.timesfm_regressor import (
    TimesFMBaggingRegressor, TimesFMRegressor, cache_stats, clear_forecast_cache,
)

ap = argparse.ArgumentParser()
ap.add_argument('--series', nargs='*', default=list(src.tsdl_config.TSDL), help='séries (padrão: as 12)')
ap.add_argument('--exec', type=int, default=30, help='execuções por combinação (artigo: 30)')
ap.add_argument('--force', action='store_true', help='refaz séries que já têm resultado salvo')
ap.add_argument('--smoke', action='store_true', help='grid mínimo e 2 execuções, salvo como erftimesfmsmoke')
ap.add_argument('--device', default=None, help="None = CPU (ou CUDA); 'mps' = GPU do Mac")
args = ap.parse_args()

experiment_id = 'erf_timesfm'   # pasta em data/result/; o mesmo do run-arima-tsdl.py
model_name = 'erftimesfm'       # arquivo: data/result/erf_timesfm/tsdl_<serie>_1erftimesfm.pkl
normalize = True                # MinMax nos resíduos, como no ERF original
model_exec = args.exec

experiment_params = {
    'linear_model_name': '1arima',
    'diff_kpss': False,
    'horizon': 1,                   # one-step-ahead (artigo)
    'align_residual_split': True,   # split dos resíduos = split da série (sem vazamento)
    'seed_per_exec': True,          # execução i -> random_state=i
}

# Tabela 4 do artigo, com o TimesFM como membro
model_parameters = {
    'estimator': [
        TimesFMRegressor(output=out, n_recent=n_recent, device=args.device)
        for out in ('point', 'median') for n_recent in (None, 8, 12)
    ],
    'n_estimators': [10, 20, 50, 100],    # m
    'max_features': [0.4, 0.6, 0.8],      # fs (Random Subspace)
    'agg_type': ['mean', 'median'],       # Aggregation Method
}

if args.smoke:  # salva com outro nome para não ser confundido com o resultado final
    model_name = 'erftimesfmsmoke'
    model_exec = 2
    model_parameters.update(
        estimator=model_parameters['estimator'][:2], n_estimators=[10], max_features=[0.6, 0.8],
    )

src.tsdl_config.apply()

for name in args.series:
    base_name = f'{src.tsdl_config.PREFIX}{name}.txt'
    src.tsdl_config.use_base(base_name)
    clear_forecast_cache()
    t0 = time.time()
    grid_search_exp.grid_seach_multiple_bases(
        hybrid_system_exp.Additive,
        TimesFMBaggingRegressor(n_jobs=1),  # n_jobs=1: o TimesFM fica num processo só
        normalize, model_parameters, experiment_params,
        model_exec, model_name, experiment_id, force=args.force,
    )
    print(f'{name}: {time.time() - t0:.0f}s  cache={cache_stats()}')
