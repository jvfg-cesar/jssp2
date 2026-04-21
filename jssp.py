from qiskit_optimization import QuadraticProgram
from utils import get_label, getLinearExp, fix_format


def get_jss_bqm(job_dict, machine_downtimes, max_time=None, stitch_kwargs=None):
    if stitch_kwargs is None:
        stitch_kwargs = {}

    scheduler = JobShopScheduler(job_dict, machine_downtimes, max_time)
    return scheduler.get_bqm(stitch_kwargs)


class Task:
    def __init__(self, job, position, compatible_machines, equipments, duration):
        self.job = job
        self.position = position
        self.compatible_machines = compatible_machines
        self.equipments = equipments
        self.duration = duration

    def __repr__(self):
        return (
            "{{job: {job}, position: {position}, compatible_machines: {compatible_machines}, duration:"
            " {duration}}}"
        ).format(**vars(self))


class KeyList:
    def __init__(self, array, key_function):
        self.array = array
        self.key_function = key_function

    def __len__(self):
        return len(self.array)

    def __getitem__(self, index):
        item = self.array[index]
        key = self.key_function(item)
        return key


class JobShopScheduler:
    def __init__(self, job_dict, machine_downtimes, max_time=None):
        self.tasks = []
        self.last_task_indices = []
        self.binary_vars = []
        self.removed_labels = []
        self.max_time = max_time
        self.model = QuadraticProgram("JSSP")
        self.machines = []
        self.equipments = []
        self.tasks_with_machine = {}
        self.tasks_with_equipment = {}
        self.machine_downtimes = machine_downtimes

        self.one_start_constraint_penalty = 1
        self.precedence_constraint_penalty = 1
        self.share_machine_constraint_penalty = 1
        self.share_equipment_constraint_penalty = 1
        self.makespan_function_max_value = 1

        # Populates self.tasks and self.max_time
        self._process_data(job_dict)

    def _process_data(self, jobs):
        tasks = []
        last_task_indices = [-1]
        total_time = 0
        max_job_time = 0

        for job_name, job_tasks in jobs.items():
            last_task_indices.append(last_task_indices[-1] + len(job_tasks))
            job_time = 0

            for i, (compatible_machines, equipments, time_span) in enumerate(job_tasks):
                tasks.append(
                    Task(job_name, i, compatible_machines, equipments, time_span)
                )
                total_time += time_span
                job_time += time_span

                for machine in compatible_machines:
                    if machine not in self.machines:
                        self.machines.append(machine)

                for equipment in equipments:
                    if equipment not in self.equipments:
                        self.equipments.append(equipment)

            if job_time > max_job_time:
                max_job_time = job_time

        self.tasks = tasks
        self.last_task_indices = last_task_indices[1:]
        self.number_of_jobs = len(self.last_task_indices)
        self.number_of_machines = len(self.machines)
        self.max_job_time = max_job_time - 1

        if self.max_time is None:
            self.max_time = total_time

        self.max_time -= 1

        # Populates self.tasks_with_machines
        for m in self.machines:
            for task in self.tasks:
                if m in task.compatible_machines:
                    if m not in self.tasks_with_machine:
                        self.tasks_with_machine[m] = []
                    self.tasks_with_machine[m].append(task)

        # Populates self.tasks_with_equipment
        for e in self.equipments:
            for task in self.tasks:
                if e in task.equipments:
                    if e not in self.tasks_with_equipment:
                        self.tasks_with_equipment[e] = []
                    self.tasks_with_equipment[e].append(task)

        self.makespan_function_max_value = (
            self.number_of_jobs
            * self.number_of_machines
            * (self.number_of_jobs - 1) ** (self.max_time)
        )
        self.one_start_constraint_penalty = self.makespan_function_max_value**2
        self.precedence_constraint_penalty = self.makespan_function_max_value**2
        self.share_machine_constraint_penalty = self.makespan_function_max_value**2
        self.share_equipment_constraint_penalty = self.makespan_function_max_value**2

    def remove_absurd_times(self):
        """
        Remove labels with task times that are too early or too late for a task to be executed
        """
        predecessor_time = 0
        current_job = self.tasks[0].job
        for task in self.tasks:
            if task.job != current_job:
                predecessor_time = 0
                current_job = task.job
            for t in range(predecessor_time):

                for machine in task.compatible_machines:
                    label = get_label(task, machine, t)
                    self.removed_labels.append(label)
            predecessor_time += task.duration
        successor_time = -1
        current_job = self.tasks[-1].job
        for task in self.tasks[::-1]:
            if task.job != current_job:
                successor_time = -1
                current_job = task.job

            successor_time += task.duration
            for t in range(successor_time):
                for machine in task.compatible_machines:
                    label = get_label(task, machine, self.max_time - t)
                    self.removed_labels.append(label)

    def add_one_start_constraint(self):
        """
        A task can start once and only once
        """
        taskId = 0
        for task in self.tasks:
            task_times = []
            for machine in task.compatible_machines:
                for t in range(self.max_time + 1):
                    label = get_label(task, machine, t)
                    if label not in self.removed_labels:
                        task_times.append(self.model.binary_var(name=label))

            self.binary_vars.append(task_times)
            linearExp = fix_format(*self.binary_vars[-1])
            self.model.linear_constraint(
                linear=linearExp,
                sense="==",
                rhs=1,
                name=f"one_start_constraint_job_{taskId}",
            )

            # Penalty
            self.model.minimize(
                linear=linearExp,
                quadratic={},
                constant=self.one_start_constraint_penalty,
            )
            taskId = taskId + 1

    def add_precedence_constraint(self):
        """
        The tasks within a job must be executed in order
        """
        id = 0
        for current_task, next_task in zip(self.tasks, self.tasks[1:]):
            if current_task.job != next_task.job:
                continue
            for t in range(self.max_time + 1):
                for tt in range(min(t + current_task.duration, self.max_time + 1)):
                    current_labels = []
                    next_labels = []
                    for machine in current_task.compatible_machines:
                        current_labels.append(get_label(current_task, machine, t))
                    for machine in next_task.compatible_machines:
                        next_labels.append(get_label(next_task, machine, tt))
                    for current_label in current_labels:
                        for next_label in next_labels:
                            if (current_label not in self.removed_labels) and (
                                next_label not in self.removed_labels
                            ):
                                linearExp = getLinearExp(
                                    self.binary_vars, current_label, next_label
                                )
                                self.model.linear_constraint(
                                    linear=fix_format(*linearExp),
                                    sense="<=",
                                    rhs=1,
                                    name=f"add_precedence_constraint_{id}",
                                )
                                id = id + 1

    def add_share_machine_constraint(self):
        """
        There can be only one job running on each machine at any given point in time
        """
        id = 0
        for m in self.machines:
            for task_1 in self.tasks_with_machine[m]:
                for task_2 in self.tasks_with_machine[m]:
                    if task_1.job == task_2.job and task_1.position == task_2.position:
                        continue
                    for t in range(self.max_time + 1):
                        for tt in range(t, min(t + task_1.duration, self.max_time + 1)):
                            current_label = get_label(task_1, m, t)
                            next_label = get_label(task_2, m, tt)
                            if (current_label not in self.removed_labels) and (
                                next_label not in self.removed_labels
                            ):
                                linearExp = getLinearExp(
                                    self.binary_vars, current_label, next_label
                                )
                                self.model.linear_constraint(
                                    linear=fix_format(*linearExp),
                                    sense="<=",
                                    rhs=1,
                                    name=f"add_share_machine_constraint_{id}",
                                )
                                id = id + 1

    def add_share_equipment_constraint(self):
        """
        There can be only one task using a equipment at any given point in time
        """
        id = 0
        for task_1 in self.tasks:
            for m_1 in task_1.compatible_machines:
                for t_1 in range(self.max_time + 1):
                    for e in task_1.equipments:
                        for task_2 in self.tasks_with_equipment[e]:
                            if (
                                task_1.job != task_2.job
                                or task_1.position != task_2.position
                            ):
                                for t_2 in range(
                                    t_1, min(t_1 + task_1.duration, self.max_time + 1)
                                ):
                                    for m_2 in task_2.compatible_machines:
                                        label_1 = get_label(task_1, m_1, t_1)
                                        label_2 = get_label(task_2, m_2, t_2)
                                        if (label_1 not in self.removed_labels) and (
                                            label_2 not in self.removed_labels
                                        ):
                                            linearExp = getLinearExp(
                                                self.binary_vars, label_1, label_2
                                            )
                                            self.model.linear_constraint(
                                                linear=fix_format(*linearExp),
                                                sense="<=",
                                                rhs=1,
                                                name=f"add_share_equipment_constraint_{id}",
                                            )
                                            id = id + 1

    def _remove_machine_downtime_labels(self):
        """
        Sets labels with impossible task times due to machine downtimes to 0.
        """
        for m in self.machine_downtimes.keys():
            for task in self.tasks_with_machine[m]:
                for begin_downtime in self.machine_downtimes[m]:
                    start = begin_downtime - task.duration + 1
                    stop = begin_downtime
                    if start < 0:
                        start = 0
                    for time in range(start, stop + 1):
                        label = get_label(task, m, time)
                        if label not in self.removed_labels:
                            self.removed_labels.append(label)

    def print_machines(self):
        print("Machines:", self.machines)

    def print_equipments(self):
        print("Equipments:", self.equipments)

    def get_bqm(self, stitch_kwargs=None):
        if stitch_kwargs is None:
            stitch_kwargs = {}

        # Apply constraints to self.model
        self.remove_absurd_times()
        self._remove_machine_downtime_labels()
        print("Removed variables: ", self.removed_labels)
        print("One start constraint penalty: ", self.one_start_constraint_penalty)
        print("Precedence constraint penalty: ", self.precedence_constraint_penalty)
        print(
            "Share machine constraint penalty: ", self.share_machine_constraint_penalty
        )
        print(
            "Share equipment constraint penalty: ",
            self.share_equipment_constraint_penalty,
        )
        print("Makespan function max value: ", self.makespan_function_max_value)
        self.add_one_start_constraint()
        self.add_precedence_constraint()
        self.add_share_machine_constraint()
        self.add_share_equipment_constraint()
        self.print_machines()
        self.print_equipments()

        return self.model
