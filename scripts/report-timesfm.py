"""
report-timesfm.py

Resume os resultados de experiment-timesfm-zeroshot.py (TimesFM sozinho, sem ensemble):
  - configuração escolhida na validação (contexto e saída) e o grid completo de RMSE de validação;
  - métricas de teste do TimesFM (RMSE, MAE, MAPE, POCID);
  - RMSE de teste ao lado do ARIMA reproduzido (run-arima-tsdl.py), do ERF-TimesFM
    (experiment-timesfm.py, se já tiver rodado) e do ARIMA / ERF_MLP / ERF_SVR do artigo;
  - teste de Diebold-Mariano (perda quadrática, h=1, correção de Harvey-Leybourne-Newbold)
    do TimesFM contra o ARIMA reproduzido.

Por que Diebold-Mariano e não Wilcoxon: o TimesFM zero-shot e o ARIMA são determinísticos
(uma execução cada), então não existem 30 RMSEs para comparar; o DM compara os erros
ponto a ponto no conjunto de teste.

Grava em data/result/timesfm_zeroshot/report_timesfm.csv (e report_timesfm_grid.csv).

Uso: .venv/bin/python scripts/report-timesfm.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
import pandas as pd
from scipy import stats

import config
import tsdl_config
from model import generics

# Tabela 6 do artigo (RMSE de teste, média de 30 execuções)
PAPER = {  # serie: (ARIMA, ERF_MLP, ERF_SVR)
    'airlines': (43.624, 16.677, 17.663), 'river': (0.505, 0.487, 0.493),
    'ibm': (7.558, 7.665, 7.697), 'lake': (0.385, 0.378, 0.377),
    'lynx': (0.201, 0.212, 0.210), 'milk': (23.009, 6.266, 6.514),
    'ozon': (1.018, 0.997, 0.994), 'paper': (176.171, 60.511, 59.696),
    'pollution': (795.927, 655.797, 673.680), 'star': (0.717, 0.293, 0.294),
    'sunspot': (21.573, 20.506, 20.898), 'temperature': (2.654, 2.642, 2.628),
}

ap = argparse.ArgumentParser()
ap.add_argument('--experiment', default='timesfm_zeroshot', help='pasta do TimesFM em data/result/')
ap.add_argument('--model', default='timesfm')
ap.add_argument('--erf-experiment', default='erf_timesfm', help='pasta do ARIMA e do ERF-TimesFM')
ap.add_argument('--erf-model', default='erftimesfm')
args = ap.parse_args()


def load(experiment, base, model):
    _, title = generics.format_names(experiment, base, f'1{model}')
    return generics.open_saved_result(title) if os.path.exists(title) else None


def diebold_mariano(y, pred_a, pred_b, h=1):
    """DM com correção HLN. Estatística < 0 => `a` tem erro menor que `b`. Devolve (estat., p)."""
    d = (y - pred_a) ** 2 - (y - pred_b) ** 2
    n = len(d)
    if np.allclose(d, 0):
        return 0.0, 1.0
    gamma = [np.sum((d[k:] - d.mean()) * (d[:n - k] - d.mean())) / n for k in range(h)]
    var_d = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = d.mean() / np.sqrt(var_d)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)


rows, grids = [], []
for name in tsdl_config.TSDL:
    base = f'{tsdl_config.PREFIX}{name}.txt'
    tfm = load(args.experiment, base, args.model)
    if tfm is None:
        print(f'{name}: sem resultado do TimesFM ainda')
        continue

    res, params = tfm[0]['experiment'].metrics_results, tfm[0]['params']
    test = res['test_metrics']
    _, _, _, test_size, _ = tsdl_config.TSDL[name]
    y_test = pd.read_csv(tsdl_config.DATA_PATH + base)['y'].values[-test_size:]

    row = {
        'serie': name,
        'contexto': params['context'],
        'contexto_len': params['context_len'],
        'saida': params['output'],
        'val_rmse': tfm[0]['val_metric'],
        'TimesFM': test['RMSE'],
        'TimesFM_MAE': test['MAE'],
        'TimesFM_MAPE': test['MAPE'],
        'TimesFM_POCID': test['POCID'],
        'ARIMA(repr.)': np.nan,
        'ARIMA(artigo)': PAPER[name][0],
        'ERF_TimesFM': np.nan,
        'ERF_MLP(artigo)': PAPER[name][1],
        'ERF_SVR(artigo)': PAPER[name][2],
        'dm_stat_vs_ARIMA': np.nan,
        'dm_p_vs_ARIMA': np.nan,
    }

    arima = load(args.erf_experiment, base, 'arima')
    if arima is not None:
        a = arima[0]['experiment'].metrics_results
        row['ARIMA(repr.)'] = a['test_metrics']['RMSE']
        row['dm_stat_vs_ARIMA'], row['dm_p_vs_ARIMA'] = diebold_mariano(
            y_test, np.asarray(res['test_predict']), np.asarray(a['test_predict']))

    erf = load(args.erf_experiment, base, args.erf_model)
    if erf is not None:
        row['ERF_TimesFM'] = np.mean([r['experiment'].metrics_results['test_metrics']['RMSE'] for r in erf])

    rows.append(row)
    grids.append(tfm[0]['grid'].assign(serie=name))

if not rows:
    raise SystemExit('Nenhum resultado encontrado. Rode antes scripts/experiment-timesfm-zeroshot.py')

df = pd.DataFrame(rows)
grid = pd.concat(grids, ignore_index=True)
pd.set_option('display.width', 200)
fmt = lambda v: f'{v:.4g}'

print('\nConfiguração escolhida na validação:')
print(df[['serie', 'contexto', 'contexto_len', 'saida', 'val_rmse']].to_string(index=False, float_format=fmt))

print('\nRMSE de validação por configuração (linhas = contexto/saída):')
pivot = grid.pivot_table(index=['context', 'output'], columns='serie', values='val_rmse', sort=False)
print(pivot.to_string(float_format=fmt))

print('\nMétricas de teste do TimesFM:')
print(df[['serie', 'TimesFM', 'TimesFM_MAE', 'TimesFM_MAPE', 'TimesFM_POCID']].to_string(index=False, float_format=fmt))

print('\nRMSE de teste comparado (ERF_TimesFM = média das 30 execuções, se existir):')
cols = ['serie', 'TimesFM', 'ARIMA(repr.)', 'ARIMA(artigo)', 'ERF_TimesFM',
        'ERF_MLP(artigo)', 'ERF_SVR(artigo)', 'dm_stat_vs_ARIMA', 'dm_p_vs_ARIMA']
print(df[cols].to_string(index=False, float_format=fmt))
print('  dm_stat < 0 => TimesFM com erro menor que o ARIMA; p < 0.05 => diferença significativa (95%)')

candidates = ['TimesFM', 'ARIMA(repr.)', 'ERF_TimesFM', 'ERF_MLP(artigo)', 'ERF_SVR(artigo)']
best = df[candidates].idxmin(axis=1, skipna=True)
print('\nMelhor RMSE por série:', dict(zip(df['serie'], best)))
wins = (df['dm_p_vs_ARIMA'] < 0.05) & (df['dm_stat_vs_ARIMA'] < 0)
losses = (df['dm_p_vs_ARIMA'] < 0.05) & (df['dm_stat_vs_ARIMA'] > 0)
print(f'TimesFM x ARIMA (DM, 95%): {wins.sum()} vitórias, {losses.sum()} derrotas, '
      f'{len(df) - wins.sum() - losses.sum()} empates')

out_dir = f'{config.MODEL_DATA_PATH}{args.experiment}/'
generics.create_path_if_not_exists(out_dir)
df.to_csv(f'{out_dir}report_{args.model}.csv', index=False)
grid.to_csv(f'{out_dir}report_{args.model}_grid.csv', index=False)
print(f'\nSalvo em {out_dir}report_{args.model}.csv e report_{args.model}_grid.csv')
