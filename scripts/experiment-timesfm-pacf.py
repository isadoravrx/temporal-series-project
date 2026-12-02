"""
experiment-timesfm-pacf.py

TimesFM sozinho (sem ARIMA e sem ensemble), em modo zero-shot, prevendo a PRÓPRIA SÉRIE com a
janela FIXA nos lags da PACF (Tabela 2 do artigo). Sem grid search.

Para que serve (controle da comparação com o ERF_TimesFM):
  - experiment-timesfm.py         -> ERF_TimesFM: ARIMA + ensemble de TimesFM no resíduo,
                                     com entrada limitada aos lags da PACF;
  - experiment-timesfm-pacf.py    -> TimesFM direto na série, com a MESMA janela (lags da PACF);
  - experiment-timesfm-zeroshot.py-> TimesFM direto na série, janela escolhida na validação.
  Com a mesma janela, a diferença entre ERF_TimesFM e este experimento vem da arquitetura
  (híbrido no resíduo x previsão direta), e não de um modelo ver mais passado que o outro.
  É também a mesma condição dos modelos MLP e SVR da Tabela 6 do artigo (janela = lags da PACF).

Protocolo:
  - 12 séries do TSDL, split treino/validação/teste e nº de lags da Tabela 2 (tsdl_config.py);
  - previsão 1 passo à frente: para prever y[t], o TimesFM recebe y[t-L:t], L = lags da PACF;
  - saída 'point' (no TimesFM 2.5 é igual à mediana);
  - sem MinMax e sem diferenciação (o TimesFM normaliza a entrada internamente);
  - determinístico -> UMA execução.

Resultado: data/result/timesfm_pacf/tsdl_<serie>_1timesfm.pkl, no mesmo formato do
experiment-timesfm-zeroshot.py, então o mesmo relatório lê:
    .venv/bin/python scripts/report-timesfm.py --experiment timesfm_pacf

Uso (na raiz do projeto):
    .venv/bin/python scripts/experiment-timesfm-pacf.py                  # 12 séries
    .venv/bin/python scripts/experiment-timesfm-pacf.py --series airlines lynx
    .venv/bin/python scripts/experiment-timesfm-pacf.py --device mps     # GPU do Mac
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
import pandas as pd

import config
import tsdl_config
from metrics import metrics
from model import generics
from model.timesfm_regressor import _get_timesfm, _run_forecast

ap = argparse.ArgumentParser()
ap.add_argument('--series', nargs='*', default=list(tsdl_config.TSDL), help='séries (padrão: as 12)')
ap.add_argument('--force', action='store_true', help='refaz séries que já têm resultado salvo')
ap.add_argument('--device', default=None, help="None = CPU (ou CUDA); 'mps' = GPU do Mac")
ap.add_argument('--batch-size', type=int, default=256)
args = ap.parse_args()

experiment_id = 'timesfm_pacf'   # pasta em data/result/
model_name = 'timesfm'           # arquivo: tsdl_<serie>_1timesfm.pkl
horizon = 1
OUTPUT = 'point'

# Os lags da PACF vão até 20; o TimesFM lê a entrada em blocos de 32, então 32 basta
# (contextos menores são completados com padding mascarado).
MAX_CONTEXT = 32

tsdl_config.apply()

# max_context, max_horizon, flip_invariance, continuous_quantile_head, normalize_inputs, device
model = _get_timesfm(MAX_CONTEXT, 128, True, True, True, args.device, args.batch_size)


def rolling_forecast(y, start, ctx_len):
    """Previsão 1 passo à frente para t = start..n-1 usando y[t-ctx_len:t]. Devolve (n-start, 2)."""
    contexts = [y[max(0, t - ctx_len):t].astype(np.float32) for t in range(start, len(y))]
    n_ctx = len(contexts)
    # Completa o último lote com contextos float32 (senão o TimesFM completa com float64 e a
    # GPU do Mac, --device mps, quebra). Ver experiment-timesfm-zeroshot.py.
    gbs = model.global_batch_size
    contexts += [np.zeros(3, dtype=np.float32)] * (-n_ctx % gbs)
    preds = _run_forecast(model, contexts, horizon, gbs)  # colunas: [point, median]
    return preds[:n_ctx]


for name in args.series:
    base_name = f'{tsdl_config.PREFIX}{name}.txt'
    fold, title = generics.format_names(experiment_id, base_name, f'{horizon}{model_name}')
    if generics.file_exists(title) and not args.force:
        print(f'{name}: já existe ({title}), pulando (use --force para refazer)')
        continue

    _, _, val_size, test_size, lags = tsdl_config.TSDL[name]
    y = pd.read_csv(config.RAW_DATA_PATH + base_name)['y'].values.astype(float)
    n = len(y)
    start = lags   # mesmo início das previsões de treino dos outros modelos (janela de lags)
    t0 = time.time()

    forecast = rolling_forecast(y, start, lags)[:, 0].astype(float)  # coluna 0 = 'point'
    elapsed = time.time() - t0

    y_val = y[n - test_size - val_size:n - test_size]
    train_predict = forecast[:n - test_size - val_size - start]
    val_predict = forecast[n - test_size - val_size - start:n - test_size - start]
    test_predict = forecast[-test_size:]

    val_metrics = metrics.gerenerate_metric_results(y_val, val_predict)
    metrics_results = {
        'train_predict': train_predict,
        'val_predict': val_predict,
        'test_predict': test_predict,
        'val_metrics': val_metrics,
        'test_metrics': metrics.gerenerate_metric_results(y[-test_size:], test_predict),
        'time_exec': {'training': 0.0, 'testing': elapsed},
    }
    params = {'context': 'lags', 'context_len': lags, 'output': OUTPUT}
    generics.save_result(fold, title, [{
        'experiment': generics.ResultExp(metrics_results),
        'val_metric': float(val_metrics['RMSE']),
        'params': params,
        # uma linha só (sem grid), no formato que o report-timesfm.py espera
        'grid': pd.DataFrame([dict(params, val_rmse=val_metrics['RMSE'])]),
    }])

    print(f"{name}: janela PACF={lags}  val_RMSE={val_metrics['RMSE']:.4g}  "
          f"teste_RMSE={metrics_results['test_metrics']['RMSE']:.4g}  ({elapsed:.0f}s)")
