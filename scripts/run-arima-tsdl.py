"""
run-arima-tsdl.py

Passo (a) do ERF: ajusta o ARIMA (auto_arima stepwise, metodologia de Hyndman) no treino
de cada uma das 12 séries, gera previsões 1 passo à frente em validação/teste e salva
como '1arima'. O Additive (ERF) carrega esse resultado para calcular os resíduos, então
isto precisa rodar ANTES de experiment-timesfm.py, com o MESMO experiment_id.

Ao final, compara o RMSE de teste com a coluna ARIMA da Tabela 6 do artigo (o ARIMA é
determinístico, então isso valida a reprodução: dados, split e configuração do ARIMA).

Uso (na raiz do projeto):
    .venv/bin/python scripts/run-arima-tsdl.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
import pandas as pd

import config
import tsdl_config
from model import arima, generics

experiment_id = 'erf_timesfm'   # pasta em data/result/; o mesmo do experiment-timesfm.py
horizon = 1
force = False

# Tabela 6 do artigo: RMSE de teste do ARIMA
PAPER_ARIMA = {
    'airlines': 43.624, 'river': 0.505, 'ibm': 7.558, 'lake': 0.385, 'lynx': 0.201, 'milk': 23.009,
    'ozon': 1.018, 'paper': 176.171, 'pollution': 795.927, 'star': 0.717, 'sunspot': 21.573,
    'temperature': 2.654,
}

tsdl_config.apply()

rows = []
for base_name in tsdl_config.BASE_NAMES:
    tsdl_config.use_base(base_name)
    m = config.BASE_INFORMATION[base_name]['m']
    print(f'\n=== {base_name} (m={m}, val={config.VAL_SIZE}, teste={config.TEST_SIZE}) ===')
    arima.exec_training_testing(base_name, experiment_id, 'arima', m, horizon, force=force)

    _, title = generics.format_names(experiment_id, base_name, f'{horizon}arima')
    pn = generics.open_saved_result(title)[0]['experiment'].metrics_results
    n_serie = len(pd.read_csv(config.RAW_DATA_PATH + base_name)['y'])
    n_prev = (len(pn['train_predict'])
              + (len(pn['val_predict']) if pn['val_predict'] is not None else 0)
              + len(pn['test_predict']))
    if n_prev != n_serie:
        raise SystemExit(f'{base_name}: previsões={n_prev} != série={n_serie}; o Additive vai falhar.')

    name = base_name[len(tsdl_config.PREFIX):].split('.')[0]
    rows.append({
        'serie': name,
        'rmse_reproduzido': pn['test_metrics']['RMSE'],
        'rmse_artigo': PAPER_ARIMA[name],
    })

df = pd.DataFrame(rows)
df['dif_%'] = 100 * (df['rmse_reproduzido'] / df['rmse_artigo'] - 1)
print('\nARIMA: RMSE de teste reproduzido x Tabela 6 do artigo')
print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
