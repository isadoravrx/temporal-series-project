"""
tsdl_config.py

Registra as 12 séries do artigo ERF (Santos Júnior et al.) no `config` sem editar o config.py.


Arquivos esperados em data/timesfm/: tsdl_<nome>.txt (gerados por scripts/prepare-tsdl-data.py).
`apply()` aponta config.RAW_DATA_PATH para essa pasta (só no processo que o chama).
"""
import config

PREFIX = 'tsdl_'
DATA_PATH = config.ROOT_PATH + '/data/timesfm/'

# nome -> (freq, total, validação, teste, lags)   [Tabela 2 do artigo]
# Obs.: Ozon é a única série fora do 60/20/20 (96/48/36); mantido como no artigo.
# Ordem: da série mais curta para a mais longa, para os scripts (que rodam nesta ordem
# quando --series não é passado) entregarem resultados das séries rápidas primeiro.
TSDL = {
    'lynx':        ('YE', 114,  23,  23, 20),
    'paper':       ('MS', 120,  24,  24, 20),
    'pollution':   ('MS', 130,  26,  26, 12),
    'airlines':    ('MS', 144,  29,  29, 16),
    'milk':        ('MS', 156,  31,  31, 17),
    'ozon':        ('MS', 180,  48,  36, 17),
    'temperature': ('MS', 240,  48,  48, 20),
    'sunspot':     ('YE', 288,  58,  58, 18),
    'ibm':         ('D',  369,  74,  74, 20),
    'lake':        ('MS', 600, 120, 120, 19),
    'star':        ('D',  600, 120, 120, 20),
    'river':       ('MS', 744, 149, 149, 16),
}

BASE_NAMES = [f'{PREFIX}{n}.txt' for n in TSDL]


def apply():
    """Registra as 12 séries em config.BASE_NAME_LIST / config.BASE_INFORMATION e lê de data/timesfm/."""
    config.RAW_DATA_PATH = DATA_PATH
    config.BASE_NAME_LIST = list(BASE_NAMES)
    for n, (freq, _, _, _, lags) in TSDL.items():
        config.BASE_INFORMATION[f'{PREFIX}{n}.txt'] = {'freq': freq, 'm': 1, 'lag_size': lags}


def use_base(base_name):
    """Prepara o config para rodar UMA série com o split 

    config.TEST_SIZE / VAL_SIZE recebem inteiros (nº de pontos); o input.py trata
    inteiros como tamanho absoluto. Por isso os scripts rodam série a série.
    """
    _, _, val, test, _ = TSDL[base_name[len(PREFIX):].split('.')[0]]
    config.BASE_NAME_LIST = [base_name]
    config.TEST_SIZE = test
    config.VAL_SIZE = val
