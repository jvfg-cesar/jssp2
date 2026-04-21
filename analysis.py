"""
analise_casos_teste.py
======================
Lê os resultados de TC_001 a TC_021 e gera figuras científicas prontas
para publicação em artigo, com legendas em português do Brasil.

Cada subgráfico é salvo em um arquivo .pdf independente:

    complexidade_jobs.pdf          — Número de tarefas (jobs) por TC
    complexidade_maquinas.pdf      — Número de máquinas por TC
    complexidade_operacoes.pdf     — Número de operações por TC

    desempenho_makespan.pdf        — Makespan obtido vs. Timespan
    desempenho_tempo_exec.pdf      — Tempo de execução do otimizador
    desempenho_valor_objetivo.pdf  — Valor final da função objetivo (QUBO)

    utilizacao_taxa.pdf            — Taxa de utilização média e mínima das máquinas
    utilizacao_ociosidade.pdf      — Tempo total ocioso das máquinas

    correlacao_ops_tempo.pdf       — N° Operações × Tempo de Execução
    correlacao_ops_makespan.pdf    — N° Operações × Makespan
    correlacao_makespan_util.pdf   — Makespan × Utilização Média
    correlacao_tempo_fval.pdf      — Tempo de Execução × Valor Objetivo

    heatmap_metricas.pdf           — Heatmap de métricas normalizadas por TC
    status_distribuicao.pdf        — Distribuição de status das soluções

    tabela_resumo.csv              — Tabela completa para LaTeX/Word

Uso:
    python analise_casos_teste.py
    python analise_casos_teste.py --root ./Results --out ./figuras_artigo
"""

import re
import ast
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize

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

DPI = 300
C1 = "#1f77b4"
C2 = "#ff7f0e"
C3 = "#2ca02c"
C4 = "#d62728"
C5 = "#9467bd"
C_GRAY = "#7f7f7f"
C_LIGHT = "#d9d9d9"


# ═════════════════════════════════════════════════════════════
#  1. LEITURA E EXTRAÇÃO DE DADOS
# ═════════════════════════════════════════════════════════════


def _parse_input(tc_dir):
    result = {"n_jobs": 0, "n_machines": 0, "n_ops": 0, "timespan": 0, "n_downtimes": 0}
    path = next(
        (tc_dir / f for f in ("input.txt", "inputs.txt") if (tc_dir / f).exists()),
        None,
    )
    if path is None:
        return result

    text = path.read_text(encoding="utf-8", errors="replace")

    jobs = None
    m = re.search(r"Jobs\s*[=:]\s*\n?\s*(\{[\s\S]*?\})\s*(?:\n|$)", text)
    if m:
        try:
            jobs = ast.literal_eval(m.group(1).strip())
        except Exception:
            m2 = re.search(r"\{['\"]job_", text)
            if m2:
                start, depth, end = m2.start(), 0, m2.start()
                for k, ch in enumerate(text[start:], start):
                    depth += (ch == "{") - (ch == "}")
                    if depth == 0:
                        end = k + 1
                        break
                try:
                    jobs = ast.literal_eval(text[start:end])
                except Exception:
                    pass

    if jobs is not None:
        result["n_jobs"] = len(jobs)
        machines_seen, ops = set(), 0
        for job_ops in jobs.values():
            for op in job_ops:
                ml = op[0] if isinstance(op[0], list) else [op[0]]
                machines_seen.update(ml)
                ops += 1
        result["n_machines"] = len(machines_seen)
        result["n_ops"] = ops

    m = re.search(r"Timespan\s*[=:]?\s*\n?\s*(\d+)", text, re.IGNORECASE)
    if m:
        result["timespan"] = int(m.group(1))

    m = re.search(r"Machine_downtimes\s*[=:]\s*(\{.*?\})", text, re.DOTALL)
    if m:
        try:
            result["n_downtimes"] = len(ast.literal_eval(m.group(1)))
        except Exception:
            pass

    return result


def _parse_output(tc_dir):
    result = {"fval": None, "optimizer_time": None, "status": None, "solver": "QAOA"}
    for fname in ("output.txt", "output_classical.txt"):
        path = tc_dir / fname
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        result["solver"] = "Clássico" if "classical" in fname else "QAOA"

        m = re.search(r"objective function value:\s*([-\d.eE+]+)", text)
        if m:
            result["fval"] = float(m.group(1))

        m = re.search(
            r"(?:Tempo total de execução|Total execution time)\s*[\(:\s][^:]*:\s*([\d.]+)",
            text,
            re.IGNORECASE,
        )
        if not m:
            m = re.search(r"time[^:]*:\s*([\d.]+)", text, re.IGNORECASE)
        if m:
            result["optimizer_time"] = float(m.group(1))

        m = re.search(r"status:\s*(\w+)", text, re.IGNORECASE)
        if m:
            result["status"] = m.group(1).upper()
        break

    return result


def _parse_solution(tc_dir):
    for fname in ("solution.csv", "solution_classical.csv"):
        path = tc_dir / fname
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        df.columns = [c.strip().lower() for c in df.columns]
        col_map = {}
        for col in df.columns:
            for t in ("job", "machine", "start", "end", "duration"):
                if t in col:
                    col_map[col] = t
        df = df.rename(columns=col_map)
        if "end" not in df.columns:
            if "duration" in df.columns and "start" in df.columns:
                df["end"] = df["start"] + df["duration"]
            else:
                return None
        return df
    return None


def _solution_metrics(df):
    m = {
        "makespan": None,
        "util_media": None,
        "util_min": None,
        "tempo_ocioso": None,
        "conflitos": 0,
    }
    if df is None or "end" not in df.columns:
        return m
    makespan = float(df["end"].max())
    m["makespan"] = makespan
    if "machine" in df.columns and "start" in df.columns:
        df = df.copy()
        df["duracao"] = df["end"] - df["start"]
        util = df.groupby("machine")["duracao"].sum()
        pct = util / makespan * 100
        m["util_media"] = float(pct.mean())
        m["util_min"] = float(pct.min())
        m["tempo_ocioso"] = float(makespan * len(util) - util.sum())
        conflitos = 0
        for _, grp in df.groupby("machine"):
            grp = grp.sort_values("start").reset_index(drop=True)
            for idx in range(len(grp) - 1):
                if grp.loc[idx + 1, "start"] < grp.loc[idx, "end"]:
                    conflitos += 1
        m["conflitos"] = conflitos
    return m


def coletar_dados(root):
    registros = []
    for i in range(1, 22):
        nome = f"TC_{i:03d}"
        tc = root / nome
        rec = {"tc": nome, "num": i, "existe": tc.exists()}
        if tc.exists():
            rec.update(_parse_input(tc))
            rec.update(_parse_output(tc))
            rec.update(_solution_metrics(_parse_solution(tc)))
        else:
            rec.update(
                {
                    k: None
                    for k in (
                        "n_jobs",
                        "n_machines",
                        "n_ops",
                        "timespan",
                        "n_downtimes",
                        "fval",
                        "optimizer_time",
                        "status",
                        "solver",
                        "makespan",
                        "util_media",
                        "util_min",
                        "tempo_ocioso",
                    )
                }
            )
            rec["conflitos"] = 0
        registros.append(rec)
    return pd.DataFrame(registros)


# ═════════════════════════════════════════════════════════════
#  2. UTILITÁRIOS DE PLOTAGEM
# ═════════════════════════════════════════════════════════════


def _tick_labels(df):
    return [f"TC{r.num:02d}" for r in df.itertuples()]


def _bar_colors(vals, cmap_name):
    if len(vals) == 0:
        return []
    vmin, vmax = vals.min(), vals.max()
    if vmax == vmin:
        vmin = vmin * 0.8 if vmin > 0 else 0.0
        vmax = vmax + 1.0
    else:
        vmin = vmin * 0.8 if vmin >= 0 else vmin * 1.2
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)
    return [cmap(norm(v)) for v in vals]


def _salvar(fig, dest):
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] {dest.name}")


def _sem_dados(ax):
    ax.text(
        0.5,
        0.5,
        "Dado não disponível",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9,
        color=C_GRAY,
        style="italic",
    )


# ═════════════════════════════════════════════════════════════
#  3. COMPLEXIDADE
# ═════════════════════════════════════════════════════════════


def _plot_barras_complexidade(df, col, titulo, cmap, outdir, nome):
    labels = _tick_labels(df)
    vals = df[col].fillna(0).astype(float).values
    cores = _bar_colors(vals, cmap)
    fig, ax = plt.subplots()
    bars = ax.bar(
        labels, vals, color=cores, edgecolor="white", linewidth=0.5, width=0.7
    )
    for bar, v in zip(bars, vals):
        if v > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + vals.max() * 0.02,
                f"{int(v)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Caso de Teste")
    ax.set_ylabel("Quantidade")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, vals.max() * 1.18)
    fig.tight_layout()
    _salvar(fig, outdir / nome)


def plot_complexidade_jobs(df, outdir):
    _plot_barras_complexidade(
        df,
        "n_jobs",
        "Número de Tarefas (Jobs) por Caso de Teste",
        "Blues",
        outdir,
        "complexidade_jobs.pdf",
    )


def plot_complexidade_maquinas(df, outdir):
    _plot_barras_complexidade(
        df,
        "n_machines",
        "Número de Máquinas por Caso de Teste",
        "Oranges",
        outdir,
        "complexidade_maquinas.pdf",
    )


def plot_complexidade_operacoes(df, outdir):
    _plot_barras_complexidade(
        df,
        "n_ops",
        "Número de Operações por Caso de Teste",
        "Greens",
        outdir,
        "complexidade_operacoes.pdf",
    )


# ═════════════════════════════════════════════════════════════
#  4. DESEMPENHO
# ═════════════════════════════════════════════════════════════


def plot_desempenho_makespan(df, outdir):
    labels = _tick_labels(df)
    x = np.arange(len(labels))
    mask_mk = df["makespan"].notna()
    mask_ts = df["timespan"].notna()
    fig, ax = plt.subplots()
    if mask_mk.any():
        ax.bar(
            x[mask_mk.values],
            df.loc[mask_mk, "makespan"],
            width=0.4,
            label="Makespan obtido",
            color=C1,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
    if mask_ts.any():
        ax.bar(
            x[mask_ts.values] + 0.4,
            df.loc[mask_ts, "timespan"],
            width=0.4,
            label="Timespan (limite)",
            color=C_GRAY,
            alpha=0.6,
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_title("Makespan Obtido vs. Timespan por Caso de Teste", fontweight="bold")
    ax.set_xlabel("Caso de Teste")
    ax.set_ylabel("Unidades de Tempo")
    ax.set_xticks(x + 0.2)
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    _salvar(fig, outdir / "desempenho_makespan.pdf")


def plot_desempenho_tempo_exec(df, outdir):
    labels = _tick_labels(df)
    x = np.arange(len(labels))
    mask = df["optimizer_time"].notna()
    fig, ax = plt.subplots()
    if mask.sum() == 0:
        _sem_dados(ax)
    else:
        vals = df.loc[mask, "optimizer_time"].values
        cores = _bar_colors(vals, "Purples")
        bars = ax.bar(
            x[mask.values],
            vals,
            color=cores,
            edgecolor="white",
            linewidth=0.5,
            width=0.7,
        )
        media = vals.mean()
        ax.axhline(
            media,
            color=C4,
            linestyle="--",
            linewidth=1.5,
            label=f"Média: {media:.1f} s",
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + vals.max() * 0.02,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, vals.max() * 1.20)
        ax.set_xticks(x[mask.values])
        ax.set_xticklabels(
            [labels[i] for i in range(len(labels)) if mask.values[i]],
            rotation=50,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Tempo (segundos)")
        ax.legend(framealpha=0.9)
    ax.set_xlabel("Caso de Teste")
    fig.tight_layout()
    _salvar(fig, outdir / "desempenho_tempo_exec.pdf")


def plot_desempenho_valor_objetivo(df, outdir):
    labels = _tick_labels(df)
    x = np.arange(len(labels))
    mask = df["fval"].notna()
    fig, ax = plt.subplots()
    if mask.sum() == 0:
        _sem_dados(ax)
    else:
        vals = df.loc[mask, "fval"].values
        cores = [C3 if v <= 0 else C4 for v in vals]
        ax.bar(
            x[mask.values],
            vals,
            color=cores,
            edgecolor="white",
            linewidth=0.5,
            width=0.7,
            alpha=0.85,
        )
        ax.axhline(0, color="black", linewidth=0.9, linestyle="-")
        ax.set_xticks(x[mask.values])
        ax.set_xticklabels(
            [labels[i] for i in range(len(labels)) if mask.values[i]],
            rotation=50,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Valor Objetivo")
        ax.legend(
            handles=[
                mpatches.Patch(color=C3, label="Viável (≤ 0)"),
                mpatches.Patch(color=C4, label="Inviável (> 0)"),
            ],
            framealpha=0.9,
        )
    ax.set_title("Valor da Função Objetivo (QUBO) por Caso de Teste", fontweight="bold")
    ax.set_xlabel("Caso de Teste")
    fig.tight_layout()
    _salvar(fig, outdir / "desempenho_valor_objetivo.pdf")


# ═════════════════════════════════════════════════════════════
#  5. UTILIZAÇÃO
# ═════════════════════════════════════════════════════════════


def plot_utilizacao_taxa(df, outdir):
    labels = _tick_labels(df)
    x = np.arange(len(labels))
    mask = df["util_media"].notna()
    fig, ax = plt.subplots()
    if mask.sum() == 0:
        _sem_dados(ax)
    else:
        xm = x[mask.values]
        vm = df.loc[mask, "util_media"].values
        vmin = df.loc[mask, "util_min"].values
        bars = ax.bar(
            xm,
            vm,
            width=0.65,
            color=C1,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.5,
            label="Utilização média (%)",
        )
        ax.plot(
            xm,
            vmin,
            "D--",
            color=C4,
            markersize=5,
            linewidth=1.5,
            label="Utilização mínima (%)",
        )
        ax.axhline(
            100,
            color=C_GRAY,
            linestyle=":",
            linewidth=1.5,
            label="100% (capacidade total)",
        )
        for bar, v in zip(bars, vm):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(xm)
        ax.set_xticklabels(
            [labels[i] for i in range(len(labels)) if mask.values[i]],
            rotation=50,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, 120)
        ax.set_ylabel("Utilização (%)")
        ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title("Taxa de Utilização das Máquinas por Caso de Teste", fontweight="bold")
    ax.set_xlabel("Caso de Teste")
    fig.tight_layout()
    _salvar(fig, outdir / "utilizacao_taxa.pdf")


def plot_utilizacao_ociosidade(df, outdir):
    labels = _tick_labels(df)
    x = np.arange(len(labels))
    mask = df["tempo_ocioso"].notna()
    fig, ax = plt.subplots()
    if mask.sum() == 0:
        _sem_dados(ax)
    else:
        xm = x[mask.values]
        vo = df.loc[mask, "tempo_ocioso"].values
        mediana = np.median(vo)
        cores = [C3 if v == 0 else C2 if v <= mediana else C4 for v in vo]
        bars = ax.bar(
            xm,
            vo,
            color=cores,
            edgecolor="white",
            linewidth=0.5,
            width=0.65,
            alpha=0.85,
        )
        offset = max(vo) * 0.015 if max(vo) > 0 else 0.1
        for bar, v in zip(bars, vo):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(xm)
        ax.set_xticklabels(
            [labels[i] for i in range(len(labels)) if mask.values[i]],
            rotation=50,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Tempo Ocioso (unidades)")
        ax.legend(
            handles=[
                mpatches.Patch(color=C3, label="Sem ociosidade"),
                mpatches.Patch(color=C2, label="Ociosidade moderada"),
                mpatches.Patch(color=C4, label="Alta ociosidade"),
            ],
            framealpha=0.9,
        )
    ax.set_title("Tempo Total Ocioso das Máquinas por Caso de Teste", fontweight="bold")
    ax.set_xlabel("Caso de Teste")
    fig.tight_layout()
    _salvar(fig, outdir / "utilizacao_ociosidade.pdf")


# ═════════════════════════════════════════════════════════════
#  6. CORRELAÇÕES
# ═════════════════════════════════════════════════════════════


def _plot_correlacao(df, cx, cy, lx, ly, titulo, outdir, nome):
    sub = df[[cx, cy, "tc"]].dropna()
    fig, ax = plt.subplots()
    if sub.empty or len(sub) < 2:
        _sem_dados(ax)
        ax.set_title(titulo, fontweight="bold")
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        fig.tight_layout()
        _salvar(fig, outdir / nome)
        return
    xv = sub[cx].values.astype(float)
    yv = sub[cy].values.astype(float)
    ax.scatter(
        xv, yv, color=C1, s=60, zorder=3, edgecolors="white", linewidths=0.5, alpha=0.9
    )
    for _, row in sub.iterrows():
        ax.annotate(
            row["tc"].replace("TC_0", "TC").replace("TC_", "TC"),
            (row[cx], row[cy]),
            fontsize=8,
            color=C_GRAY,
            xytext=(4, 3),
            textcoords="offset points",
        )
    if len(xv) >= 3:
        coef = np.polyfit(xv, yv, 1)
        xline = np.linspace(xv.min(), xv.max(), 100)
        ax.plot(
            xline,
            np.polyval(coef, xline),
            color=C4,
            linewidth=1.5,
            linestyle="--",
            label="Tendência linear",
        )
        r = float(np.corrcoef(xv, yv)[0, 1])
        ax.text(
            0.05,
            0.93,
            f"r = {r:.3f}",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_GRAY, alpha=0.8),
        )
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel(lx)
    ax.set_ylabel(ly)
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    _salvar(fig, outdir / nome)


def plot_correlacao_ops_tempo(df, outdir):
    _plot_correlacao(
        df,
        "n_ops",
        "optimizer_time",
        "N° de Operações",
        "Tempo de Execução (s)",
        "N° de Operações × Tempo de Execução",
        outdir,
        "correlacao_ops_tempo.pdf",
    )


def plot_correlacao_ops_makespan(df, outdir):
    _plot_correlacao(
        df,
        "n_ops",
        "makespan",
        "N° de Operações",
        "Makespan (unidades de tempo)",
        "N° de Operações × Makespan",
        outdir,
        "correlacao_ops_makespan.pdf",
    )


def plot_correlacao_makespan_util(df, outdir):
    _plot_correlacao(
        df,
        "makespan",
        "util_media",
        "Makespan (unidades de tempo)",
        "Utilização Média das Máquinas (%)",
        "Makespan × Utilização Média das Máquinas",
        outdir,
        "correlacao_makespan_util.pdf",
    )


def plot_correlacao_tempo_fval(df, outdir):
    _plot_correlacao(
        df,
        "optimizer_time",
        "fval",
        "Tempo de Execução (s)",
        "Valor da Função Objetivo",
        "Tempo de Execução × Valor da Função Objetivo",
        outdir,
        "correlacao_tempo_fval.pdf",
    )


# ═════════════════════════════════════════════════════════════
#  7. HEATMAP E STATUS
# ═════════════════════════════════════════════════════════════


def plot_heatmap_metricas(df, outdir):
    colunas_hm = {
        "n_ops": "N° Operações",
        "timespan": "Timespan",
        "makespan": "Makespan",
        "optimizer_time": "Tempo Exec. (s)",
        "util_media": "Util. Média (%)",
        "tempo_ocioso": "Tempo Ocioso",
    }
    sub = df[["tc"] + list(colunas_hm.keys())].copy()
    sub = sub.set_index("tc")
    sub.index = [i.replace("TC_0", "TC").replace("TC_", "TC") for i in sub.index]

    sub_norm = sub.copy().astype(float)
    for col in sub_norm.columns:
        rng = sub_norm[col].max() - sub_norm[col].min()
        sub_norm[col] = (sub_norm[col] - sub_norm[col].min()) / rng if rng > 0 else 0.0

    data_arr = sub_norm.values
    n_rows, n_cols = data_arr.shape

    fig, ax = plt.subplots(figsize=(9, max(5, n_rows * 0.38 + 1.5)))
    im = ax.imshow(
        data_arr, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1, interpolation="nearest"
    )
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(list(colunas_hm.values()), rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(sub_norm.index, fontsize=9)

    for i in range(n_rows):
        for j in range(n_cols):
            val = sub.iloc[i, j]
            if pd.notna(val):
                txt = f"{val:.1f}" if isinstance(val, float) else str(int(val))
                cor = "white" if data_arr[i, j] > 0.65 else "black"
            else:
                txt, cor = "–", C_GRAY
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=cor)

    plt.colorbar(im, ax=ax, label="Valor Normalizado (0–1)", shrink=0.85, pad=0.02)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title(
        "Métricas por Caso de Teste\n(valores originais, escala normalizada min-max)",
        fontweight="bold",
    )
    fig.tight_layout()
    _salvar(fig, outdir / "heatmap_metricas.pdf")


def plot_status_distribuicao(df, outdir):
    contagens = df["status"].value_counts()
    sem_dados = int(df["status"].isna().sum())
    if sem_dados > 0:
        contagens["Sem dados"] = sem_dados
    labels_st = contagens.index.tolist()
    valores_st = contagens.values.tolist()
    cores_st = [
        (
            C3
            if lb == "SUCCESS"
            else (
                C4
                if lb in ("INFEASIBLE", "FAILURE")
                else C_LIGHT if lb == "Sem dados" else C_GRAY
            )
        )
        for lb in labels_st
    ]
    fig, ax = plt.subplots(figsize=(5, 5))
    _, _, autotexts = ax.pie(
        valores_st,
        colors=cores_st,
        autopct="%1.0f%%",
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.2),
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
        at.set_color("white")
    ax.legend(
        handles=[
            mpatches.Patch(
                color=cores_st[i], label=f"{labels_st[i]}  ({valores_st[i]})"
            )
            for i in range(len(labels_st))
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        fontsize=11,
        framealpha=0.9,
        ncol=1,
    )
    ax.set_title("Distribuição de Status das Soluções", fontweight="bold")
    fig.tight_layout()
    _salvar(fig, outdir / "status_distribuicao.pdf")


# ═════════════════════════════════════════════════════════════
#  8. TABELA RESUMO
# ═════════════════════════════════════════════════════════════


def exportar_tabela(df, outdir):
    cols = {
        "tc": "Caso de Teste",
        "n_jobs": "Jobs",
        "n_machines": "Máquinas",
        "n_ops": "Operações",
        "timespan": "Timespan",
        "makespan": "Makespan",
        "util_media": "Util. Média (%)",
        "optimizer_time": "Tempo (s)",
        "fval": "Valor Objetivo",
        "status": "Status",
        "solver": "Solver",
    }
    out = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    for col in ("Util. Média (%)", "Tempo (s)", "Valor Objetivo", "Makespan"):
        if col in out.columns:
            out[col] = out[col].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "–")
    dest = outdir / "tabela_resumo.csv"
    out.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"  [✓] {dest.name}")
    print("\n── Tabela Resumo " + "─" * 53)
    print(out.to_string(index=False))
    print("─" * 70 + "\n")


# ═════════════════════════════════════════════════════════════
#  9. PONTO DE ENTRADA
# ═════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Gera gráficos científicos individuais para TC_001–TC_021."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Pasta raiz com as subpastas TC_001 a TC_021",
    )
    parser.add_argument(
        "--out", type=str, default=".", help="Pasta de saída para as figuras"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\nLendo casos de teste em: {root}")
    print(f"Salvando figuras em:     {outdir}\n")

    df = coletar_dados(root)
    n = df["existe"].sum()
    print(f"Casos de teste encontrados: {n}/21\n")

    if n == 0:
        print(f"AVISO: Nenhuma pasta TC_XXX encontrada em {root}")
        sys.exit(1)

    df = df[df["existe"]].copy()

    print("── Complexidade ──────────────────────────────")
    plot_complexidade_jobs(df, outdir)
    plot_complexidade_maquinas(df, outdir)
    plot_complexidade_operacoes(df, outdir)

    print("── Desempenho ────────────────────────────────")
    plot_desempenho_makespan(df, outdir)
    plot_desempenho_tempo_exec(df, outdir)
    plot_desempenho_valor_objetivo(df, outdir)

    print("── Utilização ────────────────────────────────")
    plot_utilizacao_taxa(df, outdir)
    plot_utilizacao_ociosidade(df, outdir)

    print("── Correlações ───────────────────────────────")
    plot_correlacao_ops_tempo(df, outdir)
    plot_correlacao_ops_makespan(df, outdir)
    plot_correlacao_makespan_util(df, outdir)
    plot_correlacao_tempo_fval(df, outdir)

    print("── Visão Geral ───────────────────────────────")
    plot_heatmap_metricas(df, outdir)
    plot_status_distribuicao(df, outdir)

    print("── Tabela ────────────────────────────────────")
    exportar_tabela(df, outdir)

    print(f"Concluído — 14 figuras + tabela salvos em: {outdir}\n")


if __name__ == "__main__":
    main()