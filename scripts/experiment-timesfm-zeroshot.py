"""
experiment-timesfm-zeroshot.py

TimesFM sozinho (sem ARIMA e sem ensemble), em modo zero-shot, nas 12 séries do artigo ERF.

Diferença para experiment-timesfm.py:
  - lá o TimesFM prevê os RESÍDUOS do ARIMA, dentro de um ensemble (Random Patches);
  - aqui o TimesFM prevê a PRÓPRIA SÉRIE, um único modelo, sem ARIMA.

Protocolo (o mesmo do artigo, para ficar comparável):
  - 12 séries do TSDL, split treino/validação/teste da Tabela 2 (tsdl_config.py);
  - previsão 1 passo à frente com janela deslizante: para prever y[t], o TimesFM recebe
    os valores reais y[t-C:t] (C = tamanho do contexto);
  - grid search na validação (menor RMSE) sobre o tamanho do contexto:
        nº de lags do artigo, 32, 64, 128, 256, 512 ou todo o histórico
    (a saída é sempre a 'point': no TimesFM 2.5 ela é igual à mediana; ver OUTPUTS)
  - a configuração escolhida é avaliada no teste.

Sem normalização MinMax e sem diferenciação: o TimesFM normaliza a entrada internamente.
O TimesFM zero-shot é determinístico, então há UMA execução (não 30).

Resultado: data/result/timesfm_zeroshot/tsdl_<serie>_1timesfm.pkl, no mesmo formato do
GridSearch ([{'experiment': ResultExp, 'val_metric', 'params', ...}]), para que os
notebooks/metrics.py consigam ler.

Uso (na raiz do projeto):
    .venv/bin/python scripts/experiment-timesfm-zeroshot.py                  # 12 séries
    .venv/bin/python scripts/experiment-timesfm-zeroshot.py --series airlines lynx
    .venv/bin/python scripts/experiment-timesfm-zeroshot.py --device mps     # GPU do Mac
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

experiment_id = 'timesfm_zeroshot'   # pasta em data/result/
model_name = 'timesfm'               # arquivo: tsdl_<serie>_1timesfm.pkl
horizon = 1

MAX_CONTEXT = 1024                   # maior série tem 744 pontos -> 'all' cabe inteiro
CONTEXTS = ['lags', 32, 64, 128, 256, 512, 'all']
OUTPUTS = ['point']

tsdl_config.apply()

# max_context, max_horizon, flip_invariance, continuous_quantile_head, normalize_inputs, device
model = _get_timesfm(MAX_CONTEXT, 128, True, True, True, args.device, args.batch_size)


def context_size(ctx, lags):
    if ctx == 'lags':
        return lags
    if ctx == 'all':
        return MAX_CONTEXT
    return ctx


def rolling_forecast(y, start, ctx_len):
    """Previsão 1 passo à frente para t = start..n-1 usando y[t-ctx_len:t]. Devolve (n-start, 2)."""
    contexts = [y[max(0, t - ctx_len):t].astype(np.float32) for t in range(start, len(y))]
    n_ctx = len(contexts)
    # Completa o último lote com contextos float32. Se não fizermos isso, o próprio TimesFM
    # completa com np.array([0.0]*3), que é float64, e o lote inteiro vira float64; a GPU do
    # Mac (--device mps) não aceita float64 e o forecast quebra.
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

    # índices (relativos a `start`) de cada conjunto
    i_val = slice(n - test_size - val_size - start, n - test_size - start)
    y_val = y[n - test_size - val_size:n - test_size]

    # 1) grid search na validação
    grid_rows, preds_by_ctx = [], {}
    for ctx in CONTEXTS:
        ctx_len = context_size(ctx, lags)
        if ctx_len in preds_by_ctx:          # ex.: 'all' e 512 iguais numa série curta
            preds = preds_by_ctx[ctx_len]
        else:
            preds = preds_by_ctx[ctx_len] = rolling_forecast(y, start, ctx_len)
        for j, out in enumerate(OUTPUTS):
            grid_rows.append({
                'context': ctx, 'context_len': ctx_len, 'output': out,
                'val_rmse': metrics.root_mean_square_error(y_val, preds[i_val, j]),
            })

    grid = pd.DataFrame(grid_rows)
    best = grid.loc[grid['val_rmse'].idxmin()]
    best_params = {'context': best['context'], 'context_len': int(best['context_len']),
                   'output': best['output']}

    # 2) previsões da configuração escolhida (já calculadas no grid)
    forecast = preds_by_ctx[best_params['context_len']][:, OUTPUTS.index(best_params['output'])]
    forecast = forecast.astype(float)
    train_predict = forecast[:n - test_size - val_size - start]
    val_predict = forecast[i_val]
    test_predict = forecast[-test_size:]
    elapsed = time.time() - t0

    metrics_results = {
        'train_predict': train_predict,
        'val_predict': val_predict,
        'test_predict': test_predict,
        'val_metrics': metrics.gerenerate_metric_results(y_val, val_predict),
        'test_metrics': metrics.gerenerate_metric_results(y[-test_size:], test_predict),
        'time_exec': {'training': 0.0, 'testing': elapsed},
    }
    generics.save_result(fold, title, [{
        'experiment': generics.ResultExp(metrics_results),
        'val_metric': float(best['val_rmse']),
        'params': best_params,
        'grid': grid,
    }])

    print(f"{name}: contexto={best_params['context']} ({best_params['context_len']}) "
          f"saida={best_params['output']}  val_RMSE={best['val_rmse']:.4g}  "
          f"teste_RMSE={metrics_results['test_metrics']['RMSE']:.4g}  ({elapsed:.0f}s)")
