"""
model/timesfm_regressor.py

TimesFM como base learner do ERF (Ensemble method for Residual Forecast).

No artigo, o passo (b) usa um ensemble homogêneo (MLPs ou SVRs) gerado com Random
Patches (Bagging + Random Subspace) sobre a matriz lags -> alvo da série de resíduos
do ARIMA. Aqui o base learner passa a ser o TimesFM, usado em modo zero-shot
(o `fit` não treina nada). Consequências:
  - a diversidade do ensemble vem do Random Subspace (max_features = fs): cada membro
    enxerga só um subconjunto dos lags dos resíduos, em ordem cronológica;
  - o Bagging de amostras (max_samples = bs) não tem efeito, porque não há treino;
  - a "configuração" do membro (análoga aos hidden nodes do MLP / C, epsilon e gamma
    do SVR) é a saída usada (média ou mediana) e o tamanho do contexto recente.

"""
import hashlib

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

try:  
    from .custom_bagging import CustomBaggingRegressor
except ImportError:  # execução fora do pacote (ex.: testes)
    from custom_bagging import CustomBaggingRegressor


_TFM_CACHE = {}

_FORECAST_CACHE = {}
_STATS = {'hits': 0, 'misses': 0, 'series': 0}


def clear_forecast_cache():
    """Libera as previsões guardadas (chamar ao trocar de série temporal)."""
    _FORECAST_CACHE.clear()


def cache_stats():
    return dict(_STATS, entries=len(_FORECAST_CACHE))


def _get_timesfm(max_context, max_horizon, flip_invariance, continuous_quantile_head,
                 normalize_inputs, device, batch_size):
  
    key = (max_context, max_horizon, flip_invariance, continuous_quantile_head,
           normalize_inputs, device, batch_size)
    if key not in _TFM_CACHE:
        import torch
        import timesfm

        torch.set_float32_matmul_precision("high")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch", torch_compile=False
        )
        if device is not None:
            model.model.to(device)
            model.model.device = torch.device(device)
        model.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                normalize_inputs=normalize_inputs,
                per_core_batch_size=batch_size,
                use_continuous_quantile_head=continuous_quantile_head,
                force_flip_invariance=flip_invariance,
                infer_is_positive=False,  # resíduos podem ser negativos
                fix_quantile_crossing=True,
            )
        )
        _TFM_CACHE[key] = model
    return _TFM_CACHE[key]


def _run_forecast(model, contexts, horizon, batch_size):
    """Roda o TimesFM em `contexts` (lista de arrays 1-D) e devolve (n, 2): [média, mediana]."""
    h = horizon - 1  # índice do passo desejado
    contexts = [np.asarray(c, dtype=np.float32) for c in contexts]  # MPS não aceita float64
    out = []
    for i in range(0, len(contexts), batch_size):
        point_forecast, quantile_forecast = model.forecast(
            horizon=horizon, inputs=contexts[i : i + batch_size]
        )
        point = np.asarray(point_forecast)[:, h]
        # quantile_forecast: (batch, horizonte, 10); índice 0 = média,
        # 1..9 = decis 0.1..0.9 -> índice 5 = mediana.
        median = np.asarray(quantile_forecast)[:, h, 5]
        out.append(np.stack([point, median], axis=1))
    return np.concatenate(out, axis=0)


def _forecast_matrices(model_key, horizon, matrices, batch_size):
    """Previsões [média, mediana] para cada matriz (cada linha = um contexto), usando o cache.

    Todas as matrizes ainda não vistas vão para o TimesFM numa única chamada em lote.
    """
    keys = []
    pending = {}  # chave -> matriz, sem repetição
    for mat in matrices:
        mat = np.ascontiguousarray(mat, dtype=np.float64)
        k = (model_key, horizon, mat.shape, hashlib.sha1(mat.tobytes()).hexdigest())
        keys.append(k)
        if k in _FORECAST_CACHE:
            _STATS['hits'] += 1
        elif k not in pending:
            pending[k] = mat
            _STATS['misses'] += 1

    if pending:
        model = _get_timesfm(*model_key, batch_size)
        contexts = [row for mat in pending.values() for row in mat]
        _STATS['series'] += len(contexts)
        preds = _run_forecast(model, contexts, horizon, batch_size)
        start = 0
        for k, mat in pending.items():
            _FORECAST_CACHE[k] = preds[start : start + len(mat)].astype(np.float32)
            start += len(mat)

    return [_FORECAST_CACHE[k] for k in keys]


class TimesFMRegressor(BaseEstimator, RegressorMixin):
    """Previsão 1 passo à frente dos resíduos usando TimesFM (zero-shot).

    X : (n_amostras, n_lags)  janelas de lags dos resíduos, em ordem cronológica
        (o input.py gera as colunas lag_k ... lag_1)
    y : alvo (não utilizado em modo zero-shot)
    """

    def __init__(
        self,
        max_context=32,         
        max_horizon=128,
        horizon=1,               
        flip_invariance=True,
        continuous_quantile_head=True,
        normalize_inputs=True,
        output="point",          
        n_recent=None,          
        lags_most_recent_first=False,
        batch_size=256,          
        device=None,             
        finetune=False,
    ):
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.horizon = horizon
        self.flip_invariance = flip_invariance
        self.continuous_quantile_head = continuous_quantile_head
        self.normalize_inputs = normalize_inputs
        self.output = output
        self.n_recent = n_recent
        self.lags_most_recent_first = lags_most_recent_first
        self.batch_size = batch_size
        self.device = device
        self.finetune = finetune

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        if self.finetune:
            self._finetune(X, y)
        return self

    def _finetune(self, X, y):
        raise NotImplementedError(
            "Fine-tuning do TimesFM não implementado; use finetune=False (zero-shot)."
        )

    def _model_key(self):
        return (
            self.max_context,
            self.max_horizon,
            self.flip_invariance,
            self.continuous_quantile_head,
            self.normalize_inputs,
            self.device,
        )

    def _effective_input(self, X):
        """Contextos exatamente como o TimesFM os recebe (cronológicos e truncados)."""
        X = np.asarray(X, dtype=float)
        if self.lags_most_recent_first:
            X = X[:, ::-1]  # TimesFM espera ordem cronológica (antigo -> recente)
        if self.n_recent is not None:
            X = X[:, -self.n_recent:]
        return X

    def _select_output(self, pred):
        return pred[:, 1] if self.output == "median" else pred[:, 0]

    def predict(self, X):
        (pred,) = _forecast_matrices(
            self._model_key(), self.horizon, [self._effective_input(X)], self.batch_size
        )
        return self._select_output(pred).astype(float)


class TimesFMBaggingRegressor(CustomBaggingRegressor):
    """Random Patches (CustomBaggingRegressor) para membros TimesFM.

    - O BaggingRegressor sorteia as colunas (Random Subspace) em ordem aleatória. MLP/SVR
      aprendem nessa ordem, mas o TimesFM lê a entrada como sequência temporal, então as
      colunas de cada membro são reordenadas cronologicamente depois do fit (o fit do
      TimesFM é no-op, então isso só afeta o predict).
    - O predict manda todos os membros ao TimesFM numa só chamada e agrega por média ou
      mediana (agg_type), como no módulo Aggregation Method do artigo.
    """

    def fit(self, X, y):
        super().fit(X, y)
        self.cols_to_use = [np.sort(f) for f in self.cols_to_use]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        groups = {}  # membros com a mesma configuração do TimesFM vão juntos
        for idx, (est, feat) in enumerate(zip(self.estimators_, self.cols_to_use)):
            key = (est._model_key(), est.horizon, est.batch_size)
            groups.setdefault(key, []).append((idx, est, est._effective_input(X[:, feat])))

        predictions = [None] * len(self.estimators_)
        for (model_key, horizon, batch_size), members in groups.items():
            preds = _forecast_matrices(model_key, horizon, [m[2] for m in members], batch_size)
            for (idx, est, _), pred in zip(members, preds):
                predictions[idx] = est._select_output(pred).astype(float)

        if self.agg_type == 'median':
            return np.median(predictions, axis=0)
        elif self.agg_type == 'mean':
            return np.mean(predictions, axis=0)
        raise Exception('agg type not implemented')
