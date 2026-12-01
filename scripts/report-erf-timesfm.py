"""
report-erf-timesfm.py

Resume os resultados salvos por run-arima-tsdl.py e experiment-timesfm.py no formato do artigo:
  - parâmetros selecionados na validação (como a Tabela 5);
  - RMSE médio de teste das 30 execuções ao lado do ARIMA, ERF_MLP e ERF_SVR do artigo (Tabelas 6/7);
  - teste de Wilcoxon (95%) do ERF-TimesFM contra o ARIMA reproduzido, por série.
Grava o resumo em data/result/erf_timesfm/report_erf_timesfm.csv.

Uso: .venv/bin/python scripts/report-erf-timesfm.py [--model erftimesfm]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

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
ap.add_argument('--model', default='erftimesfm')
ap.add_argument('--experiment', default='erf_timesfm')
args = ap.parse_args()

rows = []
for name in tsdl_config.TSDL:
    base = f'{tsdl_config.PREFIX}{name}.txt'
    _, t_arima = generics.format_names(args.experiment, base, '1arima')
    _, t_erf = generics.format_names(args.experiment, base, f'1{args.model}')
    if not (os.path.exists(t_arima) and os.path.exists(t_erf)):
        print(f'{name}: sem resultado ainda')
        continue

    arima = generics.open_saved_result(t_arima)[0]['experiment'].metrics_results
    runs = generics.open_saved_result(t_erf)
    erf_rmse = np.array([r['experiment'].metrics_results['test_metrics']['RMSE'] for r in runs])

    # ARIMA é determinístico: Wilcoxon das 30 execuções do ERF contra o RMSE (fixo) do ARIMA
    arima_rmse = arima['test_metrics']['RMSE']
    p = wilcoxon(erf_rmse - arima_rmse).pvalue if np.ptp(erf_rmse) > 0 else np.nan

    params = runs[0].get('params', {})
    est = params.get('estimator')
    rows.append({
        'serie': name,
        'saida': getattr(est, 'output', None),
        'n_recent': getattr(est, 'n_recent', None),
        'm': params.get('n_estimators'),
        'fs(%)': int(100 * params['max_features']) if 'max_features' in params else None,
        'agregacao': params.get('agg_type'),
        'val_rmse': runs[0]['val_metric'],
        'ARIMA(repr.)': arima_rmse,
        'ARIMA(artigo)': PAPER[name][0],
        'ERF_TimesFM': erf_rmse.mean(),
        'ERF_TimesFM_dp': erf_rmse.std(),
        'ERF_MLP(artigo)': PAPER[name][1],
        'ERF_SVR(artigo)': PAPER[name][2],
        'wilcoxon_p_vs_ARIMA': p,
    })

if not rows:
    raise SystemExit('Nenhum resultado encontrado.')

df = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print('\nParâmetros selecionados na validação (como a Tabela 5):')
print(df[['serie', 'saida', 'n_recent', 'm', 'fs(%)', 'agregacao', 'val_rmse']].to_string(index=False))
print('\nRMSE de teste (média de 30 execuções; Tabelas 6/7):')
cols = ['serie', 'ARIMA(repr.)', 'ARIMA(artigo)', 'ERF_TimesFM', 'ERF_TimesFM_dp',
        'ERF_MLP(artigo)', 'ERF_SVR(artigo)', 'wilcoxon_p_vs_ARIMA']
print(df[cols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))

best = df[['ERF_TimesFM', 'ERF_MLP(artigo)', 'ERF_SVR(artigo)', 'ARIMA(artigo)']].idxmin(axis=1)
print('\nMelhor RMSE por série:', dict(zip(df['serie'], best)))

out = f'{config.MODEL_DATA_PATH}{args.experiment}/report_{args.model}.csv'
df.to_csv(out, index=False)
print(f'\nSalvo em {out}')
