"""
report-timesfm-comparison.py

Junta numa tabela só os três experimentos com TimesFM e o ARIMA reproduzido:

  - ERF_TimesFM        : ARIMA + ensemble de TimesFM no resíduo   (experiment-timesfm.py)
  - TimesFM_PACF       : TimesFM direto na série, janela = lags da PACF (experiment-timesfm-pacf.py)
  - TimesFM_melhorjan  : TimesFM direto na série, janela escolhida na validação
                         (experiment-timesfm-zeroshot.py) -> análise complementar
  - ARIMA (reproduzido): run-arima-tsdl.py

Comparação principal: ERF_TimesFM x TimesFM_PACF. As duas abordagens recebem a mesma janela
(lags da PACF, Tabela 2), então a diferença vem da arquitetura (híbrido no resíduo x previsão
direta) e não de uma delas ver mais passado.

Testes estatísticos (95%):
  - ERF_TimesFM x TimesFM_PACF:
      * Wilcoxon (como no artigo): 30 RMSEs do ERF_TimesFM contra o RMSE fixo do TimesFM_PACF
        (o TimesFM zero-shot é determinístico: uma execução só);
      * Diebold-Mariano erro a erro no teste, uma vez para cada execução do ERF_TimesFM;
        mostra em quantas execuções cada lado é significativamente melhor.
  - Cada abordagem x ARIMA reproduzido:
      * ERF_TimesFM: Wilcoxon (30 RMSEs x RMSE fixo do ARIMA);
      * TimesFM_PACF e TimesFM_melhorjan: Diebold-Mariano (ambos determinísticos).

Os valores do artigo (Tabela 6: ARIMA, MLP, SVR, ERF_MLP, ERF_SVR) entram só como referência
numérica; não há teste contra eles porque o artigo não publica as previsões nem as 30 execuções.

Grava em data/result/timesfm_comparison/report_timesfm_comparison.csv.

Uso (na raiz do projeto):
    .venv/bin/python scripts/report-timesfm-comparison.py
    .venv/bin/python scripts/report-timesfm-comparison.py --erf-model erftimesfmsmoke   # testar com o smoke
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

# Tabela 6 do artigo (RMSE de teste; ERF = média de 30 execuções)
PAPER = {  # serie: (ARIMA, MLP, SVR, ERF_MLP, ERF_SVR)
    'airlines':    (43.624, 18.519, 45.837, 16.677, 17.663),
    'river':       (0.505, 0.525, 0.505, 0.487, 0.493),
    'ibm':         (7.558, 8.875, 8.611, 7.665, 7.697),
    'lake':        (0.385, 0.370, 0.375, 0.378, 0.377),
    'lynx':        (0.201, 0.398, 0.296, 0.212, 0.210),
    'milk':        (23.009, 9.352, 11.554, 6.266, 6.514),
    'ozon':        (1.018, 1.561, 0.930, 0.997, 0.994),
    'paper':       (176.171, 85.418, 104.707, 60.511, 59.696),
    'pollution':   (795.927, 5696.494, 946.711, 655.797, 673.680),
    'star':        (0.717, 0.377, 0.321, 0.293, 0.294),
    'sunspot':     (21.573, 29.325, 22.669, 20.506, 20.898),
    'temperature': (2.654, 2.887, 2.560, 2.642, 2.628),
}
PAPER_COLS = ['ARIMA(artigo)', 'MLP(artigo)', 'SVR(artigo)', 'ERF_MLP(artigo)', 'ERF_SVR(artigo)']
ALPHA = 0.05

ap = argparse.ArgumentParser()
ap.add_argument('--erf-experiment', default='erf_timesfm', help='pasta do ARIMA e do ERF_TimesFM')
ap.add_argument('--erf-model', default='erftimesfm', help="ex.: 'erftimesfmsmoke' para testar com o smoke")
ap.add_argument('--pacf-experiment', default='timesfm_pacf')
ap.add_argument('--grid-experiment', default='timesfm_zeroshot')
ap.add_argument('--timesfm-model', default='timesfm')
args = ap.parse_args()


def load(experiment, base, model):
    _, title = generics.format_names(experiment, base, f'1{model}')
    return generics.open_saved_result(title) if os.path.exists(title) else None


def test_pred(run):
    return np.asarray(run['experiment'].metrics_results['test_predict'], dtype=float)


def rmse(y, pred):
    return float(np.sqrt(np.mean((y - pred) ** 2)))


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


def wilcoxon_vs_fixed(runs_rmse, fixed_rmse):
    """Wilcoxon das execuções contra um valor fixo. Devolve (mediana da diferença, p)."""
    diff = np.asarray(runs_rmse) - fixed_rmse
    if np.allclose(diff, 0):
        return 0.0, 1.0
    return float(np.median(diff)), float(stats.wilcoxon(diff).pvalue)


def verdict(stat, p, a, b):
    """stat < 0 => `a` melhor. Devolve quem ganhou com significância, ou 'empate'."""
    if np.isnan(p):
        return None
    if p >= ALPHA:
        return 'empate'
    return a if stat < 0 else b


rows = []
for name in tsdl_config.TSDL:
    base = f'{tsdl_config.PREFIX}{name}.txt'
    _, _, _, test_size, lags = tsdl_config.TSDL[name]
    y = pd.read_csv(tsdl_config.DATA_PATH + base)['y'].values.astype(float)[-test_size:]

    arima = load(args.erf_experiment, base, 'arima')
    erf = load(args.erf_experiment, base, args.erf_model)
    pacf = load(args.pacf_experiment, base, args.timesfm_model)
    grid = load(args.grid_experiment, base, args.timesfm_model)

    preds = {
        'ARIMA': test_pred(arima[0]) if arima else None,
        'TimesFM_PACF': test_pred(pacf[0]) if pacf else None,
        'TimesFM_melhorjan': test_pred(grid[0]) if grid else None,
    }
    erf_preds = [test_pred(r) for r in erf] if erf else []
    for k, p in list(preds.items()) + [('ERF_TimesFM', p) for p in erf_preds]:
        if p is not None and len(p) != test_size:
            raise SystemExit(f'{name}/{k}: {len(p)} previsões de teste, esperado {test_size}')

    erf_rmse = np.array([rmse(y, p) for p in erf_preds])
    row = {
        'serie': name,
        'lags_PACF': lags,
        'janela_melhorjan': grid[0]['params']['context_len'] if grid else np.nan,
        'ARIMA(repr.)': rmse(y, preds['ARIMA']) if arima else np.nan,
        'ERF_TimesFM': erf_rmse.mean() if erf else np.nan,
        'ERF_TimesFM_dp': erf_rmse.std() if erf else np.nan,
        'n_exec_ERF': len(erf_rmse),
        'TimesFM_PACF': rmse(y, preds['TimesFM_PACF']) if pacf else np.nan,
        'TimesFM_melhorjan': rmse(y, preds['TimesFM_melhorjan']) if grid else np.nan,
        **dict(zip(PAPER_COLS, PAPER[name])),
    }

    # --- comparação principal: ERF_TimesFM x TimesFM_PACF ---------------------------------
    row['wilcoxon_p_ERF_vs_PACF'] = np.nan
    row['dm_execs_ERF_melhor'] = row['dm_execs_PACF_melhor'] = np.nan
    row['vencedor_ERF_vs_PACF'] = None
    if erf and pacf:
        med, p = wilcoxon_vs_fixed(erf_rmse, row['TimesFM_PACF'])
        row['wilcoxon_p_ERF_vs_PACF'] = p
        row['vencedor_ERF_vs_PACF'] = verdict(med, p, 'ERF_TimesFM', 'TimesFM_PACF')
        dms = [diebold_mariano(y, ep, preds['TimesFM_PACF']) for ep in erf_preds]
        row['dm_execs_ERF_melhor'] = sum(s < 0 and p < ALPHA for s, p in dms)
        row['dm_execs_PACF_melhor'] = sum(s > 0 and p < ALPHA for s, p in dms)

    # --- cada abordagem x ARIMA reproduzido ------------------------------------------------
    for label in ['ERF_TimesFM', 'TimesFM_PACF', 'TimesFM_melhorjan']:
        row[f'p_{label}_vs_ARIMA'] = np.nan
        row[f'{label}_vs_ARIMA'] = None
    if arima:
        if erf:
            med, p = wilcoxon_vs_fixed(erf_rmse, row['ARIMA(repr.)'])
            row['p_ERF_TimesFM_vs_ARIMA'] = p
            row['ERF_TimesFM_vs_ARIMA'] = verdict(med, p, 'melhor', 'pior')
        for label in ['TimesFM_PACF', 'TimesFM_melhorjan']:
            if preds[label] is not None:
                s, p = diebold_mariano(y, preds[label], preds['ARIMA'])
                row[f'p_{label}_vs_ARIMA'] = p
                row[f'{label}_vs_ARIMA'] = verdict(s, p, 'melhor', 'pior')

    rows.append(row)

df = pd.DataFrame(rows)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
fmt = lambda v: f'{v:.4g}'

missing = {
    'ARIMA': df['ARIMA(repr.)'].isna().sum(),
    f'ERF_TimesFM ({args.erf_model})': df['ERF_TimesFM'].isna().sum(),
    'TimesFM_PACF': df['TimesFM_PACF'].isna().sum(),
    'TimesFM_melhorjan': df['TimesFM_melhorjan'].isna().sum(),
}
faltando = {k: v for k, v in missing.items() if v}
if faltando:
    print('Séries sem resultado (aparecem como NaN):', faltando)
if args.erf_model != 'erftimesfm':
    print(f'ATENÇÃO: ERF_TimesFM lido de "{args.erf_model}" (não é a rodada completa).')

print('\n1) RMSE de teste (nossos experimentos):')
cols = ['serie', 'lags_PACF', 'ARIMA(repr.)', 'ERF_TimesFM', 'ERF_TimesFM_dp', 'n_exec_ERF',
        'TimesFM_PACF', 'TimesFM_melhorjan', 'janela_melhorjan']
print(df[cols].to_string(index=False, float_format=fmt))

print('\n2) Comparação principal: ERF_TimesFM x TimesFM_PACF (mesma janela = lags da PACF)')
cols = ['serie', 'ERF_TimesFM', 'TimesFM_PACF', 'wilcoxon_p_ERF_vs_PACF',
        'dm_execs_ERF_melhor', 'dm_execs_PACF_melhor', 'vencedor_ERF_vs_PACF']
print(df[cols].to_string(index=False, float_format=fmt))
print('   wilcoxon: 30 RMSEs do ERF x RMSE fixo do TimesFM_PACF; vencedor = significativo a 95%')
print('   dm_execs_*: em quantas execuções do ERF o Diebold-Mariano deu vantagem significativa a cada lado')

print('\n3) Cada abordagem x ARIMA reproduzido (melhor / pior / empate, 95%):')
cols = ['serie', 'ERF_TimesFM_vs_ARIMA', 'p_ERF_TimesFM_vs_ARIMA', 'TimesFM_PACF_vs_ARIMA',
        'p_TimesFM_PACF_vs_ARIMA', 'TimesFM_melhorjan_vs_ARIMA', 'p_TimesFM_melhorjan_vs_ARIMA']
print(df[cols].to_string(index=False, float_format=fmt))
print('   ERF_TimesFM: Wilcoxon (30 execuções); TimesFM_*: Diebold-Mariano')

print('\n4) Referência: RMSE de teste do artigo (Tabela 6) ao lado dos nossos:')
cols = ['serie', 'ERF_TimesFM', 'TimesFM_PACF', 'TimesFM_melhorjan'] + PAPER_COLS
print(df[cols].to_string(index=False, float_format=fmt))
ours = ['ERF_TimesFM', 'TimesFM_PACF', 'TimesFM_melhorjan']
best = df[ours + PAPER_COLS].idxmin(axis=1, skipna=True)
print('   Menor RMSE por série:', dict(zip(df['serie'], best)))

print('\n5) Placar:')
v = df['vencedor_ERF_vs_PACF'].dropna()
if len(v):
    print(f'   ERF_TimesFM x TimesFM_PACF ({len(v)} séries): '
          f'ERF_TimesFM {(v == "ERF_TimesFM").sum()} | TimesFM_PACF {(v == "TimesFM_PACF").sum()} '
          f'| empate {(v == "empate").sum()}')
for label in ours:
    v = df[f'{label}_vs_ARIMA'].dropna()
    if len(v):
        print(f'   {label} x ARIMA ({len(v)} séries): melhor {(v == "melhor").sum()} | '
              f'pior {(v == "pior").sum()} | empate {(v == "empate").sum()}')

out_dir = f'{config.MODEL_DATA_PATH}timesfm_comparison/'
generics.create_path_if_not_exists(out_dir)
suffix = '' if args.erf_model == 'erftimesfm' else f'_{args.erf_model}'
out = f'{out_dir}report_timesfm_comparison{suffix}.csv'
df.to_csv(out, index=False)
print(f'\nSalvo em {out}')
