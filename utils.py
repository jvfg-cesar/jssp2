import pandas as pd
import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

"""#Functions"""

def fix_format(*args):
    vals = {}
    for i in range(len(args)):
        vals[args[i].name]=1
    return vals

def get_label(task, machine, time):
    return f"{task.job}_{task.position}_{machine},{time}".format(**locals())

def getIndexs(binary_vars, current, next):
    curIndexi = 0
    curIndexj = 0
    nextIndexi = 0
    nextIndexj = 0
    indexi = 0
    indexj = 0
    for vars in binary_vars:
        indexj = 0
        for var in vars:
            if(current == var.name):
                curIndexi = indexi
                curIndexj = indexj
            if(next == var.name):
                nextIndexi = indexi
                nextIndexj = indexj
            indexj = indexj + 1
        indexi = indexi + 1
    return curIndexi, curIndexj, nextIndexi, nextIndexj

def fix_variable(var, value):
    var.set_initial_value(value)
    var.lb = value
    var.ub = value

def getLinearExp(binary_vars, current_label, next_label):
    curIndexi, curIndexj, nextIndexi, nextIndexj = getIndexs(binary_vars, current_label, next_label)
    linearExp = [binary_vars[curIndexi][curIndexj], binary_vars[nextIndexi][nextIndexj]]

    return linearExp

def fix_output(result, Jobs):
    job_names = []
    positions = []
    machines = []
    durations = []
    start_times = []
    
    for i in range(len(result.variables)):
        if(result.x[i] == 1):
            string = f"{result.variables[i]}"
            string = string.split(' ')
            string = string[0].split(',')

            job = string[0]
            startTime = int(string[1])

            job = job.split('_')

            jobName = job[0]+"_"+job[1]
            taskName = job[2]

            timeToDone = Jobs[str(jobName)][int(taskName)][2]
            endTime = timeToDone + startTime

            machine = job[3]

            job_names.append(jobName)
            positions.append(taskName)
            machines.append(machine)
            durations.append(timeToDone)
            start_times.append(startTime)
            
    df = pd.DataFrame({
    'job': job_names,
    'position': positions,
    'machine': machines,
    'duration': durations,
    'start_time': start_times
    })
    
    df['end_time'] = df['start_time'] + df['duration']

    return df

def get_colors(n):
    colormap = cm.viridis
    colors = [mcolors.rgb2hex(colormap(i/n)) for i in range(n)]
    return colors


def export_gantt_diagram(title, csv_file):

    try:
        df = pd.read_csv(csv_file)

        print(f"DataFrame shape: {df.shape}")
        print(f"DataFrame columns: {df.columns.tolist()}")
        print(f"DataFrame head:\n{df.head()}")

        required_columns = ['job', 'machine', 'start_time', 'end_time', 'duration']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame")

        df['job'] = df['job'].astype(str)
        df['machine'] = df['machine'].astype(str)
        df['start_time'] = pd.to_numeric(df['start_time'], errors='coerce')
        df['end_time'] = pd.to_numeric(df['end_time'], errors='coerce')
        df['duration'] = pd.to_numeric(df['duration'], errors='coerce')

        # Verificar se há valores NaN após conversão
        if df[['start_time', 'end_time', 'duration']].isna().any().any():
            print("Warning: Some numeric values could not be converted properly")
            print(df[df[['start_time', 'end_time', 'duration']].isna().any(axis=1)])

        unique_jobs = df['job'].unique()
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']

        job_color_map = {}
        for i, job in enumerate(unique_jobs):
            job_color_map[job] = colors[i % len(colors)]

        df['color'] = df['job'].map(job_color_map)

        if df['color'].isna().any():
            print("Warning: Some jobs didn't get colors assigned")
            df['color'].fillna('gray', inplace=True)

        print(f"Color assignment:\n{df[['job', 'color']].drop_duplicates()}")

        fig, ax = plt.subplots(figsize=(12, 8))

        unique_machines = sorted(df['machine'].unique())
        machine_positions = {machine: i for i, machine in enumerate(unique_machines)}

        for idx, row in df.iterrows():
            machine_pos = machine_positions[row['machine']]
            ax.barh(
                machine_pos,
                row['duration'],
                left=row['start_time'],
                height=0.6,
                color=row['color'],
                alpha=0.7,
                edgecolor='black',
                linewidth=0.5
            )

            # Adicionar texto com o nome do job
            ax.text(
                row['start_time'] + row['duration'] / 2,
                machine_pos,
                row['job'],
                ha='center',
                va='center',
                fontsize=8,
                fontweight='bold'
            )

        ax.set_yticks(range(len(unique_machines)))
        ax.set_yticklabels([f'Machine {m}' for m in unique_machines])
        ax.set_xlabel('Time')
        ax.set_ylabel('Machines')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        legend_handles = []
        for job, color in job_color_map.items():
            legend_handles.append(mpatches.Patch(color=color, label=job))

        ax.legend(handles=legend_handles, loc='upper right')

        plt.tight_layout()

        output_file = f"Results/{title}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"Gantt diagram saved as: {output_file}")

    except Exception as e:
        print(f"Error in export_gantt_diagram: {e}")
        import traceback
        traceback.print_exc()
        raise e

def plot_and_save_cost_function_graph(iteration_list, cost_function_value_list, filename="Results/qaoa_cost_function_over_iterations.png"):

    clean_cost_values = []
    for val in cost_function_value_list:
        if isinstance(val, complex):
            clean_cost_values.append(val.real)
        else:
            clean_cost_values.append(float(val))

    plt.figure(figsize=(10, 6))
    plt.plot(iteration_list, cost_function_value_list, marker='o', linestyle='-', color='b')
    plt.title('QAOA Cost Function Value Over Iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Cost Function Value')
    plt.grid(True)

    # Salvar o gráfico em um arquivo PNG
    plt.savefig(filename)
    
    # Exibir o gráfico
    plt.show()



