"""
convergencia_overview.py
========================
Lê os arquivos convergencia.csv de TC_001 a TC_021 e gera uma
visualização unificada da convergência das funções de custo do QAOA.

Pré-requisito: cada pasta TC_XXX deve conter um arquivo convergencia.csv
gerado automaticamente pelo qubo_local_demo.py (veja patch abaixo).

Formato esperado do convergencia.csv:
    iteracao,custo

Saídas:
    convergencia_todas.pdf   — todas as curvas sobrepostas
    convergencia_grid.pdf    — grade individual por TC (até 21 painéis)
    convergencia_mediana.pdf — banda de dispersão + mediana entre TCs

Uso:
    python convergencia_overview.py
    python convergencia_overview.py --root ./Results --out ./figuras_artigo
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.cm as cm
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

plt.rcParams.update({
    'axes.grid': False,
    'axes.facecolor': 'white',
    'axes.edgecolor': 'black',

    'ytick.right': True,
    'ytick.left': True,
    'ytick.direction': 'in',
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'xtick.minor.size': 3,
    'ytick.minor.size': 3,
    'xtick.color': 'black',
    'ytick.color': 'black',

    "figure.figsize": (7.2, 4.0),
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    'font.size': 14,

    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11,
    'lines.linewidth': 2
})

DPI    = 300
C_GRAY = "#7f7f7f"
C_REF  = "#d62728"   # vermelho — linha de referência / mínimo


# ─────────────────────────────────────────────────────────────
#  Leitura dos dados
# ─────────────────────────────────────────────────────────────

def carregar_convergencias(root: Path) -> dict[str, pd.DataFrame]:
    """
    Retorna dict {TC_XXX: DataFrame(iteracao, custo)} para todos os TCs
    que possuem convergencia.csv.

    Estratégias de detecção de colunas (em ordem de prioridade):
      1. Busca por palavras-chave nos nomes das colunas
      2. Fallback posicional: assume col[0]=iteracao, col[1]=custo
      3. Arquivo de coluna única: gera índice automático como iteracao
    """
    dados = {}
    avisos = []

    for i in range(1, 22):
        nome = f"TC_{i:03d}"
        csv_path = root / nome / "convergencia.csv"
        if not csv_path.exists():
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            avisos.append(f"  [!] {nome}: erro ao ler CSV — {e}")
            continue

        if df.empty:
            avisos.append(f"  [!] {nome}: convergencia.csv está vazio")
            continue

        df.columns = [c.strip().lower() for c in df.columns]

        # Estratégia 1: palavras-chave nos nomes
        PALAVRAS_ITER  = ("iter",)
        PALAVRAS_CUSTO = ("custo", "cost", "valor", "value", "mean",
                          "energy", "obj", "loss", "fval", "func", "fcn")

        col_iter  = next((c for c in df.columns
                          if any(k in c for k in PALAVRAS_ITER)), None)
        col_custo = next((c for c in df.columns
                          if any(k in c for k in PALAVRAS_CUSTO)), None)

        # Estratégia 2: fallback posicional (2+ colunas)
        if (col_iter is None or col_custo is None) and len(df.columns) >= 2:
            col_iter  = df.columns[0]
            col_custo = df.columns[1]
            avisos.append(
                f"  [~] {nome}: colunas '{col_iter}' e '{col_custo}' "
                f"detectadas por posição"
            )

        # Estratégia 3: coluna única → índice como iteração
        if col_custo is None and len(df.columns) == 1:
            col_custo = df.columns[0]
            df.insert(0, "iteracao_auto", np.arange(len(df)))
            col_iter = "iteracao_auto"
            avisos.append(
                f"  [~] {nome}: coluna única '{col_custo}' — "
                f"índice gerado automaticamente como iteração"
            )

        if col_iter is None or col_custo is None:
            avisos.append(
                f"  [!] {nome}: não foi possível identificar colunas. "
                f"Colunas encontradas: {list(df.columns)}"
            )
            continue

        df = df.rename(columns={col_iter: "iteracao", col_custo: "custo"})
        df = df[["iteracao", "custo"]].copy()
        df["iteracao"] = pd.to_numeric(df["iteracao"], errors="coerce")

        # Suporta valores complexos gravados como "(x+0j)" — extrai parte real
        def _para_real(v):
            s = str(v).strip()
            # tenta conversão direta primeiro
            try:
                return float(s)
            except ValueError:
                pass
            # remove parênteses e extrai parte real de "(x+yj)" ou "x+yj"
            try:
                return complex(s.strip("()")).real
            except ValueError:
                return float("nan")

        df["custo"] = df["custo"].apply(_para_real)
        df = df.dropna().reset_index(drop=True)

        if df.empty:
            avisos.append(f"  [!] {nome}: sem linhas numéricas válidas após conversão")
            continue

        dados[nome] = df

    if avisos:
        print("\n".join(avisos))

    return dados


# ─────────────────────────────────────────────────────────────
#  Utilitários
# ─────────────────────────────────────────────────────────────

def _salvar(fig: plt.Figure, dest: Path) -> None:
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] {dest.name}")


def _cor_por_tc(n: int) -> list:
    """Paleta contínua com n cores distintas."""
    cmap = cm.get_cmap("tab20" if n <= 20 else "hsv")
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def _custo_minimo_acumulado(serie: pd.Series) -> pd.Series:
    """Mínimo acumulado — mostra a melhor solução encontrada até a iteração t."""
    return serie.cummin()


# ─────────────────────────────────────────────────────────────
#  Figura 1 — Sobreposição de todas as curvas
# ─────────────────────────────────────────────────────────────

def plot_convergencia_todas(dados: dict, outdir: Path) -> None:
    """
    Todas as curvas de convergência (valor bruto do callback) sobrepostas
    num único eixo, com destaque para o mínimo final de cada TC e linha
    de referência em y = 0.
    """
    nomes  = sorted(dados.keys())
    cores  = _cor_por_tc(len(nomes))

    fig, ax = plt.subplots()

    for nome, cor in zip(nomes, cores):
        df  = dados[nome]
        its = df["iteracao"].values.astype(float)
        cst = df["custo"].values.astype(float)

        ax.plot(its, cst, color=cor, alpha=0.75, linewidth=1.0)

        # Marca o valor mínimo final
        idx_min = np.argmin(cst)
        ax.scatter(its[idx_min], cst[idx_min],
                   color=cor, s=28, zorder=4,
                   edgecolors="white", linewidths=0.5)

    # Linha de referência y = 0
    ax.axhline(0, color=C_REF, linestyle="--", linewidth=1.5,
               label="Referência: custo = 0")

    # Legenda apenas com a linha de referência
    # (cada curva corresponde a um caso de teste — ver caption da figura)
    ax.legend(loc="upper right", framealpha=0.9)

    ax.set_xlabel("Iteração")
    ax.set_ylabel("Valor da Função de Custo")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=10))
    fig.tight_layout()
    _salvar(fig, outdir / "convergencia_todas.pdf")
    ax.set_title("Convergência da Função de Custo QAOA — Todos os Casos de Teste",
                 fontweight="bold")


# ─────────────────────────────────────────────────────────────
#  Figura 2 — Grade individual (um painel por TC)
# ─────────────────────────────────────────────────────────────

def plot_convergencia_grid(dados: dict, outdir: Path) -> None:
    """
    Grade com um subgráfico por TC mostrando:
      — curva bruta do callback (azul)
      — mínimo acumulado (laranja tracejado)
      — linha em y = 0 (vermelho pontilhado)
    """
    nomes = sorted(dados.keys())
    n     = len(nomes)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 3.6, nrows * 2.8))
    axes_flat = axes.flat if hasattr(axes, "flat") else [axes]

    for ax, nome in zip(axes_flat, nomes):
        df  = dados[nome]
        its = df["iteracao"].values.astype(float)
        cst = df["custo"].values.astype(float)
        acc = _custo_minimo_acumulado(pd.Series(cst)).values

        ax.plot(its, cst, color="#1f77b4", alpha=0.8,
                linewidth=1.0, label="Custo por iteração")
        ax.plot(its, acc, color="#ff7f0e", linestyle="--",
                linewidth=1.5, label="Mínimo acumulado")
        ax.axhline(0, color=C_REF, linestyle=":",
                   linewidth=1.0, alpha=0.8)

        # Anotação do valor mínimo atingido
        v_min = cst.min()
        ax.annotate(f"mín: {v_min:.2f}",
                    xy=(its[np.argmin(cst)], v_min),
                    xytext=(0.55, 0.08), textcoords="axes fraction",
                    fontsize=8, color="#ff7f0e",
                    arrowprops=dict(arrowstyle="->", color="#ff7f0e",
                                   lw=0.8, connectionstyle="arc3,rad=0.2"))

        ax.set_title(nome.replace("TC_0", "TC").replace("TC_", "TC"),
                     fontweight="bold", fontsize=9)
        ax.set_xlabel("Iteração", fontsize=8)
        ax.set_ylabel("Custo", fontsize=8)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

    # Oculta painéis vazios
    for ax in list(axes_flat)[n:]:
        ax.set_visible(False)

    # Legenda compartilhada na última linha
    legend_elements = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.5,
               label="Custo por iteração"),
        Line2D([0], [0], color="#ff7f0e", linestyle="--",
               linewidth=1.5, label="Mínimo acumulado"),
        Line2D([0], [0], color=C_REF, linestyle=":",
               linewidth=1.5, label="Referência: custo = 0"),
    ]
    fig.legend(handles=legend_elements,
               loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.01),
               fontsize=11, framealpha=0.9)

    fig.suptitle("Convergência da Função de Custo QAOA por Caso de Teste",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _salvar(fig, outdir / "convergencia_grid.pdf")


# ─────────────────────────────────────────────────────────────
#  Figura 3 — Banda de dispersão + mediana
# ─────────────────────────────────────────────────────────────

def plot_convergencia_mediana(dados: dict, outdir: Path) -> None:
    """
    Interpola todas as curvas para um eixo comum de iterações e exibe:
      — Banda cinza: intervalo interquartil (P25–P75) entre TCs
      — Banda clara:  mínimo–máximo
      — Linha sólida: mediana entre TCs
      — Linha tracejada: média entre TCs
    Permite comparar a tendência central de convergência e a dispersão
    do comportamento do QAOA entre instâncias.
    """
    nomes = sorted(dados.keys())

    # Comprimento máximo comum
    max_iter = max(df["iteracao"].max() for df in dados.values())
    eixo_comum = np.arange(0, int(max_iter) + 1)

    # Interpola cada curva para o eixo comum
    matriz = []
    for df in [dados[n] for n in nomes]:
        its = df["iteracao"].values.astype(float)
        cst = df["custo"].values.astype(float)
        interp = np.interp(eixo_comum, its, cst,
                           left=cst[0], right=cst[-1])
        matriz.append(interp)
    matriz = np.array(matriz)   # shape (n_tcs, n_iters)

    mediana = np.median(matriz, axis=0)
    media   = matriz.mean(axis=0)
    p25     = np.percentile(matriz, 25, axis=0)
    p75     = np.percentile(matriz, 75, axis=0)
    p_min   = matriz.min(axis=0)
    p_max   = matriz.max(axis=0)

    fig, ax = plt.subplots()

    # Banda mínimo–máximo
    ax.fill_between(eixo_comum, p_min, p_max,
                    alpha=0.12, color="#1f77b4", label="Intervalo total (mín–máx)")

    # Banda IQR
    ax.fill_between(eixo_comum, p25, p75,
                    alpha=0.30, color="#1f77b4", label="Intervalo interquartil (P25–P75)")

    # Mediana e média
    ax.plot(eixo_comum, mediana, color="#1f77b4", linewidth=2,
            label="Mediana entre TCs")
    ax.plot(eixo_comum, media, color="#ff7f0e", linewidth=1.5,
            linestyle="--", label="Média entre TCs")

    # Referência y = 0
    ax.axhline(0, color=C_REF, linestyle=":", linewidth=1.5,
               label="Referência: custo = 0")

    # Anotação do ponto de estabilização da mediana
    # (primeira iteração onde |Δmediana| < 1% da amplitude total)
    amp = mediana.max() - mediana.min()
    delta = np.abs(np.diff(mediana))
    estab_idx = next(
        (i + 1 for i in range(len(delta)) if amp > 0 and delta[i] < 0.01 * amp),
        len(eixo_comum) - 1,
    )
    ax.axvline(eixo_comum[estab_idx], color=C_GRAY, linestyle="--",
               linewidth=1.0, alpha=0.7)
    ax.text(eixo_comum[estab_idx] + max_iter * 0.01,
            ax.get_ylim()[0] if ax.get_ylim()[0] != 0 else mediana.min(),
            f"Estabilização\n≈ iter {eixo_comum[estab_idx]}",
            fontsize=9, color=C_GRAY, va="bottom")

    ax.set_title(
        "Dispersão da Convergência entre Casos de Teste\n"
        f"(n = {len(nomes)} TCs com dados de convergência)",
        fontweight="bold",
    )
    ax.set_xlabel("Iteração")
    ax.set_ylabel("Valor da Função de Custo")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=10))
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    _salvar(fig, outdir / "convergencia_mediana.pdf")


# ─────────────────────────────────────────────────────────────
#  Ponto de entrada
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualização unificada de convergência QAOA para TC_001–TC_021.")
    parser.add_argument("--root", type=str, default=".",
        help="Pasta raiz com subpastas TC_001 a TC_021")
    parser.add_argument("--out", type=str, default=".",
        help="Pasta de saída para as figuras")
    args   = parser.parse_args()
    root   = Path(args.root).resolve()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\nLendo convergências em: {root}")

    # ── Diagnóstico de primeiro nível ────────────────────────────
    tc_dirs   = sorted(root.glob("TC_*"))
    csv_achados = [d / "convergencia.csv" for d in tc_dirs
                   if (d / "convergencia.csv").exists()]
    print(f"Subpastas TC_* encontradas: {len(tc_dirs)}")
    print(f"Arquivos convergencia.csv encontrados: {len(csv_achados)}")
    if csv_achados:
        # Mostra cabeçalho do primeiro arquivo para diagnóstico de colunas
        import pandas as _pd
        _df = _pd.read_csv(csv_achados[0])
        print(f"Colunas de {csv_achados[0].parent.name}/convergencia.csv: "
              f"{list(_df.columns)}  ({len(_df)} linhas)")
    print()
    # ─────────────────────────────────────────────────────────────

    dados = carregar_convergencias(root)

    if not dados:
        # Diagnóstico: lista o que realmente existe nas subpastas TC_XXX
        encontrados = []
        for i in range(1, 22):
            tc = root / f"TC_{i:03d}"
            if tc.exists():
                arquivos = [f.name for f in sorted(tc.iterdir()) if f.is_file()]
                encontrados.append(f"  TC_{i:03d}/  →  {', '.join(arquivos) if arquivos else '(vazia)'}")

        print("\nNENHUM convergencia.csv carregado com sucesso.")
        print("\nArquivos encontrados nas subpastas:")
        if encontrados:
            print("\n".join(encontrados))
        else:
            print(f"  Nenhuma subpasta TC_XXX encontrada em: {root}")
            print("  Verifique se o --root aponta para a pasta que contém TC_001, TC_002, ...")
        print(
            "\nSe os arquivos convergencia.csv existem mas não foram carregados,"
            "\nexecute novamente — o script agora exibe o motivo exato acima."
        )
        return

    n = len(dados)
    print(f"TCs com convergencia.csv: {n}/21")
    print(f"  {', '.join(sorted(dados.keys()))}\n")
    print(f"Salvando figuras em: {outdir}\n")

    plot_convergencia_todas(dados, outdir)

    if n >= 2:
        plot_convergencia_grid(dados, outdir)
        plot_convergencia_mediana(dados, outdir)
    else:
        print("  [!] Pelo menos 2 TCs necessários para grade e banda de dispersão.")

    print(f"\nConcluído.")


if __name__ == "__main__":
    main()