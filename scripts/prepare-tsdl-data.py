"""
prepare_tsdl_data.py

Baixa o pacote R `tsdl` (Time Series Data Library), seleciona as 12 séries usadas
no artigo ERF, aplica os ajustes necessários e grava cada uma no formato que o
seu `input.py` espera: arquivo `<nome>.txt` com uma coluna chamada `y`.

Uso:
    pip install rdata pandas numpy
    python scripts/prepare-tsdl-data.py            # grava em data/timesfm/ (padrão)

Os arquivos saem com prefixo (padrão `tsdl_`, ex.: tsdl_airlines.txt)

Ajustes aplicados :
  - Lynx   : o artigo usa log10(lynx) completo (114 obs.). O tsdl só traz 105
             (faltam as 9 primeiras), então elas são completadas com os valores
             de `datasets::lynx` do R.
  - Sunspot: o tsdl traz 289 obs. (1700-1988); o artigo usa 288 -> remove a última.
  - Todas  : coluna renomeada para `y`, extensão `.txt`, sem índice.
"""
import argparse
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import rdata

TSDL_URL = "https://raw.githubusercontent.com/FinYang/tsdl/master/data/tsdl.rda"

# 9 primeiras observações de datasets::lynx (1821-1829), ausentes no tsdl.
LYNX_MISSING_HEAD = [269, 321, 585, 871, 1475, 2821, 3928, 5943, 4950]

SERIES = {
    "airlines":    ("international airline passengers", 144),
    "river":       ("monthly flows, colorado river lees ferry", 744),
    "ibm":         ("ibm common stock closing prices: daily, 17th may 1961", 369),
    "lake":        ("monthly lake erie levels", 600),
    "lynx":        ("annual number of lynx trapped, mackenzie river", 105),
    "milk":        ("adjusted for month length", 156),
    "ozon":        ("ozone concentration, azusa", 180),
    "paper":       ("printing and writing paper", 120),
    "pollution":   ("monthly shipment of pollution equipment", 130),
    "star":        ("variable star", 600),
    "sunspot":     ("sunspot numbers. 1700", 289),
    "temperature": ("air temperature (deg. f) nottingham castle 1920-1939", 240),
}

# Tabela 1 do artigo: (tamanho final, média, mín, máx)
PAPER = {
    "airlines":    (144, 280.3, 104.0, 622.0),
    "river":       (744, 1.2, 0.1, 9.8),
    "ibm":         (369, 478.5, 306.0, 603.0),
    "lake":        (600, 15.0, 10.0, 20.0),
    "lynx":        (114, 2.9, 1.6, 3.8),
    "milk":        (156, 746.5, 561.1, 960.8),
    "ozon":        (180, 5.1, 1.6, 9.5),
    "paper":       (120, 713.7, 215.2, 1006.9),
    "pollution":   (130, 1439.3, 120.9, 5566.1),
    "star":        (600, 17.1, 0.0, 34.0),
    "sunspot":     (288, 48.4, 0.0, 190.2),
    "temperature": (240, 49.0, 31.3, 66.5),
}

def load_tsdl(cache_path):
    if not os.path.exists(cache_path):
        print(f"Baixando {TSDL_URL} ...")
        urllib.request.urlretrieve(TSDL_URL, cache_path)

    def ts_ctor(obj, attrs):
        # mantém só o vetor numérico e os atributos (descrição etc.)
        return {"x": np.asarray(obj, dtype=float), "attrs": dict(attrs)}

    parsed = rdata.parser.parse_file(cache_path)
    ctors = {**rdata.conversion.DEFAULT_CLASS_MAP, "ts": ts_ctor, "mts": ts_ctor}
    return rdata.conversion.convert(parsed, constructor_dict=ctors)["tsdl"]


def description(item):
    d = item["attrs"].get("description", "")
    if isinstance(d, (list, tuple, np.ndarray)):
        d = d[0] if len(d) else ""
    return str(d).lower()


def pick_series(tsdl, key, size):
    matches = []
    for i, item in enumerate(tsdl):
        x = item["x"]
        if x.ndim == 1 and len(x) == size and key in description(item):
            matches.append(i)
    if len(matches) != 1:
        raise RuntimeError(
            f"Esperava 1 série para '{key}' (n={size}), achei {len(matches)}: {matches}"
        )
    return matches[0], tsdl[matches[0]]["x"]


def validate(name, x):
    n, mean, lo, hi = PAPER[name]
    ok = (
        len(x) == n
        and abs(x.mean() - mean) <= 0.06
        and abs(x.min() - lo) <= 0.06
        and abs(x.max() - hi) <= 0.06
    )
    status = "OK" if ok else "DIVERGE"
    print(
        f"{name:12s} n={len(x):4d} (artigo {n})  média={x.mean():9.2f} ({mean})  "
        f"mín={x.min():8.2f} ({lo})  máx={x.max():8.2f} ({hi})  {status}"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "timesfm"),
        help="pasta de saída (padrão: data/timesfm, onde o tsdl_config.py procura)",
    )
    ap.add_argument("--cache", default="tsdl.rda", help="onde guardar o .rda baixado")
    ap.add_argument("--prefix", default="tsdl_", help="prefixo dos arquivos gerados")
    ap.add_argument("--overwrite", action="store_true", help="permite sobrescrever arquivos existentes")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    targets = {n: os.path.join(args.out, f"{args.prefix}{n}.txt") for n in SERIES}
    existing = [p for p in targets.values() if os.path.exists(p)]
    if existing and not args.overwrite:
        sys.exit("Arquivos já existem (use --overwrite ou outro --prefix):\n  " + "\n  ".join(existing))
    tsdl = load_tsdl(args.cache)
    print(f"tsdl carregado: {len(tsdl)} séries\n")

    all_ok = True
    for name, (key, size) in SERIES.items():
        idx, x = pick_series(tsdl, key, size)

        if name == "lynx":
            # tsdl começa em 2577 (1830); completa com as 9 primeiras e aplica log10
            assert x[0] == 2577, "Lynx do tsdl mudou: reveja o ajuste"
            x = np.log10(np.array(LYNX_MISSING_HEAD + list(x), dtype=float))
        elif name == "sunspot":
            x = x[:288]

        all_ok &= validate(name, x)
        pd.DataFrame({"y": x}).to_csv(targets[name], index=False)

    if not all_ok:
        print("\nATENÇÃO: alguma série diverge da Tabela 1 do artigo.", file=sys.stderr)
        sys.exit(1)
    print(f"\n12 arquivos ({args.prefix}*.txt) gravados em {args.out}")
    print("Próximo passo: scripts/run-arima-tsdl.py")


if __name__ == "__main__":
    main()
