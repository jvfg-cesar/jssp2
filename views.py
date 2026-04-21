"""
views.py
========
Geração de gráficos e análises para casos de teste QUBO/QAOA (Job-Shop Scheduling).

Cada função recebe o caminho da pasta do caso de teste (ex: "TC_001/")
e gera os gráficos correspondentes.

Estrutura esperada de cada pasta de caso de teste:
    TC_XXX/
        input.txt              → definição dos jobs e timespan
        output.txt             → resultado do QAOA (ou output_classical.txt)
        solution.csv           → solução processada (job, machine, start, end)
        Gantt-Chart.png        → diagrama de Gantt já gerado pelo demo
        qaoa_cost_function.png → gráfico de convergência já gerado pelo demo

Uso:
    from views import generate_all_views
    generate_all_views("TC_001/")

    # Ou individualmente:
    from views import (
        plot_cost_function,
        plot_gantt_from_csv,
        plot_machine_utilization,
        plot_job_timeline,
        plot_solution_heatmap,
        plot_makespan_summary,
        generate_all_views,
    )
"""

import os
import re
import ast
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from pathlib import Path

matplotlib.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ─────────────────────────────────────────────
# Paleta de cores consistente entre gráficos
# ─────────────────────────────────────────────
PALETTE = [
    "#2563EB", "#16A34A", "#DC2626", "#D97706",
    "#7C3AED", "#0891B2", "#DB2777", "#65A30D",
]


# ══════════════════════════════════════════════
#  PARSERS DE ARQUIVOS
# ══════════════════════════════════════════════

def _parse_input(tc_dir: str) -> dict:
    """
    Lê input.txt e retorna dict com:
        jobs        → dict original de jobs
        timespan    → int
        downtimes   → dict
    """
    path = Path(tc_dir) / "input.txt"
    result = {"jobs": {}, "timespan": 0, "downtimes": {}}

    if not path.exists():
        warnings.warn(f"input.txt não encontrado em {tc_dir}")
        return result

    text = path.read_text(encoding="utf-8")

    # Jobs
    m = re.search(r"Jobs\s*=\s*(\{.*?\})\s*\n", text, re.DOTALL)
    if m:
        try:
            result["jobs"] = ast.literal_eval(m.group(1))
        except Exception:
            pass

    # Timespan
    m = re.search(r"Timespan:\s*(\d+)", text)
    if m:
        result["timespan"] = int(m.group(1))

    # Downtimes
    m = re.search(r"Machine_downtimes:\s*(\{.*?\})", text, re.DOTALL)
    if m:
        try:
            result["downtimes"] = ast.literal_eval(m.group(1))
        except Exception:
            pass

    return result


def _parse_output(tc_dir: str) -> dict:
    """
    Lê output.txt (ou output_classical.txt) e extrai:
        fval            → float  (valor da função objetivo)
        optimizer_time  → float  (segundos)
        variables       → dict {nome: valor}
        status          → str
    """
    for fname in ("output.txt", "output_classical.txt"):
        path = Path(tc_dir) / fname
        if path.exists():
            break
    else:
        warnings.warn(f"Nenhum output.txt encontrado em {tc_dir}")
        return {}

    text = path.read_text(encoding="utf-8")
    result = {"source": fname}

    # Valor objetivo
    m = re.search(r"objective function value:\s*([-\d.eE+]+)", text)
    if m:
        result["fval"] = float(m.group(1))

    # Tempo de execução
    m = re.search(r"Tempo total de execução.*?:\s*([\d.]+)", text)
    if m:
        result["optimizer_time"] = float(m.group(1))

    # Status
    m = re.search(r"status:\s*(\w+)", text)
    if m:
        result["status"] = m.group(1)

    # Variáveis de decisão  (x_<job>_<machine>_<t> = 0/1)
    variables = {}
    for name, val in re.findall(r"(x[\w_]+)\s+([\d.]+)", text):
        variables[name] = int(float(val))
    result["variables"] = variables

    return result


def _load_solution_csv(tc_dir: str) -> pd.DataFrame | None:
    """
    Carrega solution.csv com colunas esperadas:
        job, machine, start, end   (ou variações próximas)
    Retorna None se o arquivo não existir.
    """
    for fname in ("solution.csv", "solution_classical.csv"):
        path = Path(tc_dir) / fname
        if path.exists():
            df = pd.read_csv(path)
            df.columns = [c.strip().lower() for c in df.columns]
            return df
    warnings.warn(f"solution.csv não encontrado em {tc_dir}")
    return None


# ══════════════════════════════════════════════
#  1. GRÁFICO DA FUNÇÃO DE CUSTO (QAOA)
# ══════════════════════════════════════════════

def plot_cost_function(
    tc_dir: str,
    iteration_list: list | None = None,
    cost_list: list | None = None,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """
    Plota a convergência da função de custo do QAOA ao longo das iterações.

    Se iteration_list / cost_list forem None, tenta ler do output.txt
    (apenas se existir uma seção de histórico).  Para uso direto durante
    a execução, passe as listas coletadas pelo callback.

    Parâmetros
    ----------
    tc_dir         : pasta do caso de teste
    iteration_list : lista de iterações (int)
    cost_list      : lista de valores de custo (float)
    save           : salva a figura em <tc_dir>/qaoa_cost_function.png
    show           : exibe interativamente

    Retorna
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    if iteration_list and cost_list:
        x = iteration_list
        y = cost_list
    else:
        # Sem dados em memória → tenta ler imagem já existente como fallback
        img_path = Path(tc_dir) / "qaoa_cost_function.png"
        if img_path.exists():
            img = plt.imread(str(img_path))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title("Função de Custo QAOA (imagem salva)", fontsize=13)
            if save:
                fig.savefig(img_path, bbox_inches="tight")
            if show:
                plt.show()
            return fig
        else:
            ax.text(0.5, 0.5, "Dados de iteração não disponíveis",
                    ha="center", va="center", transform=ax.transAxes, fontsize=12)
            ax.set_title("Função de Custo QAOA", fontsize=13)
            return fig

    # Linha principal
    ax.plot(x, y, color=PALETTE[0], linewidth=2, label="Custo médio")

    # Mínimo destacado
    min_idx = int(np.argmin(y))
    ax.scatter(x[min_idx], y[min_idx], color=PALETTE[2], zorder=5,
               s=80, label=f"Mínimo: {y[min_idx]:.4f} (iter {x[min_idx]})")

    # Linha de tendência (média móvel)
    if len(y) >= 5:
        window = max(3, len(y) // 10)
        ma = pd.Series(y).rolling(window, min_periods=1).mean()
        ax.plot(x, ma, color=PALETTE[3], linewidth=1.5,
                linestyle="--", alpha=0.8, label=f"Média móvel ({window})")

    ax.set_xlabel("Iteração", fontsize=11)
    ax.set_ylabel("Valor da Função de Custo", fontsize=11)
    ax.set_title("Convergência da Função de Custo – QAOA", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()

    if save:
        out = Path(tc_dir) / "qaoa_cost_function.png"
        fig.savefig(out, bbox_inches="tight")
        print(f"[views] Gráfico salvo: {out}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  2. DIAGRAMA DE GANTT (a partir do CSV)
# ══════════════════════════════════════════════

def plot_gantt_from_csv(
    tc_dir: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure | None:
    """
    Gera diagrama de Gantt a partir de solution.csv.

    Colunas esperadas no CSV (case-insensitive):
        job | machine | start | end

    Parâmetros
    ----------
    tc_dir : pasta do caso de teste
    save   : salva como <tc_dir>/Gantt-Chart.png
    show   : exibe interativamente

    Retorna
    -------
    fig ou None se CSV não disponível
    """
    df = _load_solution_csv(tc_dir)
    if df is None:
        return None

    # Normaliza nomes de colunas
    col_map = {}
    for col in df.columns:
        for target in ("job", "machine", "start", "end", "duration"):
            if target in col:
                col_map[col] = target
    df = df.rename(columns=col_map)

    required = {"job", "machine", "start"}
    if not required.issubset(df.columns):
        warnings.warn(f"CSV não contém colunas necessárias: {required}")
        return None

    if "end" not in df.columns and "duration" in df.columns:
        df["end"] = df["start"] + df["duration"]
    elif "end" not in df.columns:
        warnings.warn("CSV sem coluna 'end' ou 'duration'.")
        return None

    df["duration_plot"] = df["end"] - df["start"]

    jobs = sorted(df["job"].unique())
    machines = sorted(df["machine"].unique())
    job_colors = {j: PALETTE[i % len(PALETTE)] for i, j in enumerate(jobs)}

    fig, ax = plt.subplots(figsize=(max(8, int(df["end"].max()) + 2), max(4, len(machines) * 0.9 + 1)))

    yticks, ylabels = [], []
    for i, machine in enumerate(machines):
        sub = df[df["machine"] == machine]
        for _, row in sub.iterrows():
            ax.barh(
                y=i,
                width=row["duration_plot"],
                left=row["start"],
                color=job_colors[row["job"]],
                edgecolor="white",
                height=0.6,
                linewidth=1.2,
            )
            ax.text(
                row["start"] + row["duration_plot"] / 2, i,
                str(row["job"]),
                ha="center", va="center",
                fontsize=8, color="white", fontweight="bold",
            )
        yticks.append(i)
        ylabels.append(f"Máquina {machine}")

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_xlabel("Tempo", fontsize=11)
    ax.set_title("Diagrama de Gantt – Solução QAOA", fontsize=13, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color=job_colors[j], label=str(j)) for j in jobs
    ]
    ax.legend(handles=legend_patches, title="Jobs", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=9)

    makespan = df["end"].max()
    ax.axvline(makespan, color=PALETTE[2], linestyle="--", linewidth=1.2,
               label=f"Makespan = {makespan}")
    ax.set_xlim(left=0)
    fig.tight_layout()

    if save:
        out = Path(tc_dir) / "Gantt-Chart.png"
        fig.savefig(out, bbox_inches="tight")
        print(f"[views] Gráfico salvo: {out}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  3. UTILIZAÇÃO DAS MÁQUINAS
# ══════════════════════════════════════════════

def plot_machine_utilization(
    tc_dir: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure | None:
    """
    Barras horizontais mostrando o tempo total de uso de cada máquina
    e a taxa de utilização em relação ao makespan.

    Parâmetros
    ----------
    tc_dir : pasta do caso de teste
    save   : salva como <tc_dir>/machine_utilization.png
    show   : exibe interativamente
    """
    df = _load_solution_csv(tc_dir)
    if df is None:
        return None

    col_map = {}
    for col in df.columns:
        for t in ("machine", "start", "end", "duration"):
            if t in col:
                col_map[col] = t
    df = df.rename(columns=col_map)

    if "end" not in df.columns and "duration" in df.columns:
        df["end"] = df["start"] + df["duration"]

    if "machine" not in df.columns or "end" not in df.columns:
        return None

    df["busy"] = df["end"] - df["start"]
    makespan = df["end"].max()
    util = df.groupby("machine")["busy"].sum().reset_index()
    util["utilization_pct"] = (util["busy"] / makespan * 100).round(1)
    util = util.sort_values("machine")

    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, len(util) * 0.8 + 1)))

    # Esquerda: tempo ocupado absoluto
    axes[0].barh(
        util["machine"].astype(str),
        util["busy"],
        color=PALETTE[0],
        edgecolor="white",
        height=0.5,
    )
    axes[0].set_xlabel("Tempo Ocupado (unidades)", fontsize=10)
    axes[0].set_title("Tempo Ocupado por Máquina", fontsize=11, fontweight="bold")
    for i, row in util.iterrows():
        axes[0].text(row["busy"] + 0.05, str(row["machine"]), f"{row['busy']:.1f}",
                     va="center", fontsize=9)

    # Direita: taxa de utilização %
    colors_util = [PALETTE[1] if v >= 80 else PALETTE[3] if v >= 50 else PALETTE[2]
                   for v in util["utilization_pct"]]
    axes[1].barh(
        util["machine"].astype(str),
        util["utilization_pct"],
        color=colors_util,
        edgecolor="white",
        height=0.5,
    )
    axes[1].axvline(100, color="grey", linestyle="--", linewidth=1)
    axes[1].set_xlim(0, 115)
    axes[1].set_xlabel("Utilização (%)", fontsize=10)
    axes[1].set_title("Taxa de Utilização por Máquina", fontsize=11, fontweight="bold")
    for i, row in util.iterrows():
        axes[1].text(row["utilization_pct"] + 1, str(row["machine"]),
                     f"{row['utilization_pct']}%", va="center", fontsize=9)

    fig.suptitle(f"Utilização das Máquinas  (Makespan = {makespan})",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        out = Path(tc_dir) / "machine_utilization.png"
        fig.savefig(out, bbox_inches="tight")
        print(f"[views] Gráfico salvo: {out}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  4. TIMELINE POR JOB
# ══════════════════════════════════════════════

def plot_job_timeline(
    tc_dir: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure | None:
    """
    Diagrama de Gantt organizado por Job (eixo Y) em vez de Máquina.
    Útil para analisar ociosidade entre operações de um mesmo job.

    Parâmetros
    ----------
    tc_dir : pasta do caso de teste
    save   : salva como <tc_dir>/job_timeline.png
    show   : exibe interativamente
    """
    df = _load_solution_csv(tc_dir)
    if df is None:
        return None

    col_map = {}
    for col in df.columns:
        for t in ("job", "machine", "start", "end", "duration"):
            if t in col:
                col_map[col] = t
    df = df.rename(columns=col_map)

    if "end" not in df.columns and "duration" in df.columns:
        df["end"] = df["start"] + df["duration"]
    if "job" not in df.columns or "end" not in df.columns:
        return None

    df["dur"] = df["end"] - df["start"]
    jobs = sorted(df["job"].unique())
    machines = sorted(df["machine"].unique()) if "machine" in df.columns else []
    machine_colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(machines)}

    fig, ax = plt.subplots(figsize=(max(8, int(df["end"].max()) + 2), max(4, len(jobs) * 1.0 + 1)))

    for i, job in enumerate(jobs):
        sub = df[df["job"] == job]
        # Lacunas de ociosidade
        if len(sub) > 1:
            sub_sorted = sub.sort_values("start")
            for _, (r1, r2) in enumerate(zip(
                    sub_sorted.itertuples(), list(sub_sorted.itertuples())[1:])):
                if r2.start > r1.end:
                    ax.barh(i, r2.start - r1.end, left=r1.end,
                            color="#E5E7EB", edgecolor="none", height=0.55)

        for _, row in sub.iterrows():
            color = machine_colors.get(row.get("machine", 0), PALETTE[0])
            ax.barh(i, row["dur"], left=row["start"],
                    color=color, edgecolor="white", height=0.55, linewidth=1)
            label = f"M{row['machine']}" if "machine" in df.columns else ""
            ax.text(row["start"] + row["dur"] / 2, i, label,
                    ha="center", va="center", fontsize=8,
                    color="white", fontweight="bold")

    ax.set_yticks(range(len(jobs)))
    ax.set_yticklabels([str(j) for j in jobs], fontsize=10)
    ax.set_xlabel("Tempo", fontsize=11)
    ax.set_title("Timeline por Job", fontsize=13, fontweight="bold")

    if machines:
        legend_patches = [
            mpatches.Patch(color=machine_colors[m], label=f"Máquina {m}")
            for m in machines
        ]
        ax.legend(handles=legend_patches, title="Máquinas",
                  bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)

    idle_patch = mpatches.Patch(color="#E5E7EB", label="Ociosidade")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [idle_patch], labels=labels + ["Ociosidade"],
              title="Legenda", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)

    ax.set_xlim(left=0)
    fig.tight_layout()

    if save:
        out = Path(tc_dir) / "job_timeline.png"
        fig.savefig(out, bbox_inches="tight")
        print(f"[views] Gráfico salvo: {out}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  5. HEATMAP DE OCUPAÇÃO (Máquina × Tempo)
# ══════════════════════════════════════════════

def plot_solution_heatmap(
    tc_dir: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure | None:
    """
    Heatmap discreto (Máquina × Slot de tempo) indicando qual job ocupa
    cada slot.  Útil para detectar conflitos e ociosidade de forma visual.

    Parâmetros
    ----------
    tc_dir : pasta do caso de teste
    save   : salva como <tc_dir>/solution_heatmap.png
    show   : exibe interativamente
    """
    df = _load_solution_csv(tc_dir)
    if df is None:
        return None

    col_map = {}
    for col in df.columns:
        for t in ("job", "machine", "start", "end", "duration"):
            if t in col:
                col_map[col] = t
    df = df.rename(columns=col_map)

    if "end" not in df.columns and "duration" in df.columns:
        df["end"] = df["start"] + df["duration"]
    if not {"job", "machine", "start", "end"}.issubset(df.columns):
        return None

    machines = sorted(df["machine"].unique())
    jobs = sorted(df["job"].unique())
    job_idx = {j: i + 1 for i, j in enumerate(jobs)}  # 0 = vazio
    makespan = int(df["end"].max())

    grid = np.zeros((len(machines), makespan), dtype=int)
    machine_idx = {m: i for i, m in enumerate(machines)}

    for _, row in df.iterrows():
        m_i = machine_idx[row["machine"]]
        j_i = job_idx[row["job"]]
        t_start = int(row["start"])
        t_end = int(row["end"])
        grid[m_i, t_start:t_end] = j_i

    # Colormap customizado
    n_jobs = len(jobs)
    cmap_colors = ["#F3F4F6"] + PALETTE[:n_jobs]
    cmap = matplotlib.colors.ListedColormap(cmap_colors)
    bounds = list(range(n_jobs + 2))
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(max(8, makespan * 0.6 + 2), max(3, len(machines) * 0.8 + 1.5)))
    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto",
                   extent=[-0.5, makespan - 0.5, len(machines) - 0.5, -0.5])

    ax.set_yticks(range(len(machines)))
    ax.set_yticklabels([f"Máquina {m}" for m in machines], fontsize=10)
    ax.set_xlabel("Slot de Tempo", fontsize=11)
    ax.set_title("Heatmap de Ocupação (Máquina × Tempo)", fontsize=13, fontweight="bold")
    ax.set_xticks(range(makespan))

    # Grid
    ax.set_xticks(np.arange(-0.5, makespan, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(machines), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)

    # Legenda
    legend_patches = [mpatches.Patch(color="#F3F4F6", label="Vazio")]
    for j in jobs:
        legend_patches.append(mpatches.Patch(color=PALETTE[job_idx[j] - 1], label=str(j)))
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=9, title="Jobs")

    fig.tight_layout()

    if save:
        out = Path(tc_dir) / "solution_heatmap.png"
        fig.savefig(out, bbox_inches="tight")
        print(f"[views] Gráfico salvo: {out}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  6. RESUMO DO CASO DE TESTE (painel de métricas)
# ══════════════════════════════════════════════

def plot_makespan_summary(
    tc_dir: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """
    Painel visual com as principais métricas do caso de teste:
        • Makespan obtido vs. makespan ótimo teórico (timespan do input)
        • Tempo de execução do otimizador
        • Valor final da função objetivo
        • Número de jobs, máquinas, operações

    Parâmetros
    ----------
    tc_dir : pasta do caso de teste
    save   : salva como <tc_dir>/summary.png
    show   : exibe interativamente
    """
    inp = _parse_input(tc_dir)
    out = _parse_output(tc_dir)
    df = _load_solution_csv(tc_dir)

    tc_name = Path(tc_dir).name

    # Métricas derivadas
    n_jobs = len(inp.get("jobs", {}))
    n_machines = 0
    n_ops = 0
    for job_ops in inp.get("jobs", {}).values():
        for op in job_ops:
            machines_list = op[0] if isinstance(op[0], list) else [op[0]]
            n_machines = max(n_machines, max(machines_list) if machines_list else 0)
            n_ops += 1

    makespan_obtained = df["end"].max() if df is not None and "end" in df.columns else None
    if makespan_obtained is None and df is not None:
        for col in df.columns:
            if "end" in col or "finish" in col:
                makespan_obtained = df[col].max()

    timespan = inp.get("timespan", None)
    fval = out.get("fval", None)
    opt_time = out.get("optimizer_time", None)
    status = out.get("status", "N/A")

    # ── Layout ──────────────────────────────────
    fig = plt.figure(figsize=(12, 5))
    fig.patch.set_facecolor("#0F172A")

    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.4,
                          left=0.05, right=0.95, top=0.82, bottom=0.1)

    def _metric_ax(ax, value, label, unit="", color=PALETTE[0], note=""):
        ax.set_facecolor("#1E293B")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        val_str = f"{value:.2f}" if isinstance(value, float) else str(value) if value is not None else "–"
        ax.text(0.5, 0.62, val_str + (" " + unit if unit else ""),
                ha="center", va="center", transform=ax.transAxes,
                fontsize=22, fontweight="bold", color=color)
        ax.text(0.5, 0.22, label,
                ha="center", va="center", transform=ax.transAxes,
                fontsize=9, color="#94A3B8")
        if note:
            ax.text(0.5, 0.05, note,
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=7, color="#64748B", style="italic")

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]

    _metric_ax(axes[0], n_jobs, "Nº de Jobs", color=PALETTE[0])
    _metric_ax(axes[1], n_machines, "Nº de Máquinas", color=PALETTE[1])
    _metric_ax(axes[2], n_ops, "Operações Totais", color=PALETTE[4])
    _metric_ax(axes[3], timespan, "Timespan (input)", "slots", color=PALETTE[3])

    _metric_ax(axes[4], makespan_obtained, "Makespan Obtido", "slots", color=PALETTE[2])
    _metric_ax(axes[5], fval, "Valor Objetivo (QUBO)", color=PALETTE[7] if len(PALETTE) > 7 else PALETTE[0])
    _metric_ax(axes[6], opt_time, "Tempo Otimização", "s", color=PALETTE[5])
    _metric_ax(axes[7], status, "Status", color="#22C55E" if status == "SUCCESS" else "#EF4444")

    fig.suptitle(f"Resumo do Caso de Teste – {tc_name}",
                 fontsize=15, fontweight="bold", color="white", y=0.97)

    if save:
        out_path = Path(tc_dir) / "summary.png"
        fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[views] Gráfico salvo: {out_path}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  7. COMPARAÇÃO ENTRE MÚLTIPLOS CASOS DE TESTE
# ══════════════════════════════════════════════

def plot_comparison(
    tc_dirs: list[str],
    metric: str = "makespan",
    save_to: str | None = None,
    show: bool = False,
) -> plt.Figure:
    """
    Gráfico de barras comparando múltiplos casos de teste em uma métrica.

    Parâmetros
    ----------
    tc_dirs : lista de pastas de casos de teste
    metric  : "makespan" | "fval" | "optimizer_time"
    save_to : caminho para salvar (None = não salva)
    show    : exibe interativamente

    Retorna
    -------
    fig
    """
    labels, values = [], []

    for tc_dir in tc_dirs:
        name = Path(tc_dir).name
        labels.append(name)

        if metric == "makespan":
            df = _load_solution_csv(tc_dir)
            if df is not None:
                for col in df.columns:
                    if "end" in col or "finish" in col:
                        values.append(df[col].max())
                        break
                else:
                    values.append(None)
            else:
                values.append(None)
        elif metric in ("fval", "optimizer_time"):
            out = _parse_output(tc_dir)
            values.append(out.get(metric))
        else:
            values.append(None)

    metric_labels = {
        "makespan": "Makespan (slots)",
        "fval": "Valor da Função Objetivo",
        "optimizer_time": "Tempo de Otimização (s)",
    }

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.5 + 2), 5))
    x = range(len(labels))
    bar_vals = [v if v is not None else 0 for v in values]
    bars = ax.bar(x, bar_vals,
                  color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))],
                  edgecolor="white", width=0.55)

    for bar, val in zip(bars, values):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(bar_vals) * 0.01,
                    f"{val:.2f}" if isinstance(val, float) else str(val),
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel(metric_labels.get(metric, metric), fontsize=11)
    ax.set_title(f"Comparação de Casos de Teste – {metric_labels.get(metric, metric)}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_to:
        fig.savefig(save_to, bbox_inches="tight")
        print(f"[views] Gráfico de comparação salvo: {save_to}")
    if show:
        plt.show()
    return fig


# ══════════════════════════════════════════════
#  FUNÇÃO PRINCIPAL: gerar tudo de uma vez
# ══════════════════════════════════════════════

def generate_all_views(
    tc_dir: str,
    iteration_list: list | None = None,
    cost_list: list | None = None,
    show: bool = False,
) -> dict[str, plt.Figure]:
    """
    Gera e salva todos os gráficos disponíveis para um caso de teste.

    Parâmetros
    ----------
    tc_dir         : pasta do caso de teste (ex: "TC_001/")
    iteration_list : (opcional) lista de iterações do callback QAOA
    cost_list      : (opcional) lista de custos do callback QAOA
    show           : se True, exibe os gráficos interativamente

    Retorna
    -------
    dict com {nome_grafico: figura}
    """
    print(f"\n[views] ══ Gerando views para: {tc_dir} ══")
    figs = {}

    figs["cost_function"] = plot_cost_function(
        tc_dir, iteration_list=iteration_list, cost_list=cost_list,
        save=True, show=show
    )
    figs["gantt"] = plot_gantt_from_csv(tc_dir, save=True, show=show)
    figs["machine_utilization"] = plot_machine_utilization(tc_dir, save=True, show=show)
    figs["job_timeline"] = plot_job_timeline(tc_dir, save=True, show=show)
    figs["solution_heatmap"] = plot_solution_heatmap(tc_dir, save=True, show=show)
    figs["summary"] = plot_makespan_summary(tc_dir, save=True, show=show)

    generated = [k for k, v in figs.items() if v is not None]
    print(f"[views] ✓ {len(generated)} gráficos gerados: {generated}\n")

    plt.close("all")
    return figs


# ══════════════════════════════════════════════
#  INTEGRAÇÃO DIRETA COM qubo_local_demo.py
# ══════════════════════════════════════════════
#
#  Adicione ao final do qubo_local_demo.py:
#
#   from views import generate_all_views
#   generate_all_views(
#       tc_dir="Results/",
#       iteration_list=iteration_list,
#       cost_list=cost_function_value_list,
#   )
#
# ══════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Uso: python views.py <pasta_do_tc>  [pasta_tc2 ...]")
        print("Ex:  python views.py TC_001/")
        sys.exit(0)

    if len(sys.argv) == 2:
        generate_all_views(sys.argv[1], show=False)
    else:
        # Múltiplas pastas → gerar views individuais + gráfico de comparação
        for tc in sys.argv[1:]:
            generate_all_views(tc, show=False)

        print("\n[views] Gerando gráfico comparativo...")
        for metric in ("makespan", "fval", "optimizer_time"):
            plot_comparison(
                sys.argv[1:],
                metric=metric,
                save_to=f"comparison_{metric}.png",
            )