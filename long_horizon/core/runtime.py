"""Run one continuous episode. The supervisor alone changes skills or finishes."""
from .contracts import CONTINUE, FINISH, IDLE, STOP, Decision, InvalidDecision, StepResult
from .packet import History, build, sensor_frame


def run(task, goal, observation, supervisor, factories, advance, *,
        guard=None, safety_abort=None, on_query=None, event_sink=None):
    """`safety_abort(skill)` may only abort. `on_query` records public inputs and
    receives nothing back. Task scoring belongs after this function returns."""
    if set(factories) != {s.name for s in task.skills}:
        raise ValueError("One executor factory per declared skill is required")
    invoke = guard or (lambda callback: callback())
    history = History(task)
    history.add(sensor_frame(observation), 0)
    counts = {s.name: 0 for s in task.skills}
    activations = {s.name: 0 for s in task.skills}
    previous, events = [], []
    active, executor = IDLE, None
    actions = decisions = skill_actions = invalid_total = invalid_run = 0
    pending, pending_votes = None, 0
    claimed = False
    status, reason = "failed", "decision_budget_exhausted"

    def emit(event, **values):
        record = dict(event=event, action_count=actions, **values)
        events.append(record)
        if event_sink:
            event_sink(record)

    def cancel():
        nonlocal executor
        if executor is not None:
            current, executor = executor, None
            invoke(current.cancel)

    def allowed(command):
        if command == CONTINUE:
            return active != IDLE
        if command == STOP:
            return True
        if command not in task.transitions[active]:
            return False
        return command == FINISH or activations[command] < task.skill(command).max_activations

    try:
        while decisions < task.max_decisions:
            packet = build(task, goal, history.selected(), active, skill_actions, previous)
            if on_query:
                on_query(packet, dict(decision=decisions, action_count=actions, skill=active,
                                      skill_actions=skill_actions, activation=sum(activations.values())))
            problem = None
            try:
                choice = invoke(lambda: supervisor.choose(packet))
                if not isinstance(choice, Decision) or choice.command not in task.commands:
                    raise InvalidDecision("Supervisor must return a task command")
                requested = choice.command
                # Re-selecting the active skill means keep going.
                if requested == active:
                    requested = CONTINUE
                if not allowed(requested):
                    problem = "not_allowed:" + requested
            except InvalidDecision as error:
                problem, requested = "invalid:" + str(error), None
            decisions += 1
            if problem:
                invalid_total += 1
                invalid_run += 1
                pending, pending_votes = None, 0
                emit("rejected_decision", problem=problem, current_skill=active)
                if active == IDLE or invalid_run >= task.max_consecutive_invalid:
                    status, reason = "invalid_decision", problem
                    break
                command = CONTINUE
            else:
                invalid_run = 0
                emit("supervisor_decision", command=requested, current_skill=active)
                command = requested
                needed = task.votes.get(requested, 1)
                if requested == CONTINUE or needed == 1 or active == IDLE:
                    pending, pending_votes = None, 0
                else:
                    pending_votes = pending_votes + 1 if pending == requested else 1
                    pending = requested
                    if pending_votes < needed:
                        emit("awaiting_confirmation", command=requested, votes=pending_votes)
                        command = CONTINUE
                    else:
                        pending, pending_votes = None, 0
            if command == STOP:
                status, reason = "stopped", "supervisor_requested_stop"
                break
            if command == FINISH:
                claimed = True
                status, reason = "claimed_complete", "supervisor_claimed_complete"
                break
            if actions >= task.total_actions:
                reason = "action_budget_exhausted"
                break
            if command != CONTINUE:
                cancel()
                if active != IDLE:
                    previous.append(active)
                executor = factories[command]()
                try:
                    invoke(lambda: executor.activate(observation))
                except RuntimeError as error:
                    emit("activation_failed", skill=command, message=str(error))
                    status, reason = "failed", command + "_activation_failed"
                    break
                emit("skill_activated", skill=command, previous=active)
                active, skill_actions = command, 0
                activations[command] += 1
            remaining = task.skill(active).max_actions - skill_actions
            # Whole chunks only, so every later query stays on the cadence.
            if min(remaining, task.total_actions - actions) < task.cadence:
                reason = active + "_action_budget_exhausted" if remaining < task.cadence else "action_budget_exhausted"
                break
            ended = False
            for _ in range(task.cadence):
                if safety_abort is not None and invoke(lambda: safety_abort(active)):
                    status, reason, ended = "aborted", "safety_watchdog_abort", True
                    break
                action = invoke(lambda: executor.action(observation))
                if not isinstance(action, dict) or not action or action.get("done", False):
                    raise ValueError("Executors must supply physical actions, not terminate the task")
                step = advance(action, active)
                if not isinstance(step, StepResult):
                    raise ValueError("advance must return a StepResult")
                observation = step.observation
                actions += 1
                skill_actions += 1
                counts[active] += 1
                if step.terminated or step.truncated:
                    status, reason, ended = "aborted", "physical_episode_terminated", True
                    break
            if ended:
                break
            history.add(sensor_frame(observation), actions)
    except Exception as error:
        status, reason = "error", type(error).__name__ + ": " + str(error)
        emit("execution_error", error_type=type(error).__name__, message=str(error))
    finally:
        try:
            cancel()
        except Exception as error:
            status, reason, claimed = "error", "executor_cancellation_failed: " + str(error), False
    emit("supervision_finished", status=status, reason=reason, claimed_complete=claimed)
    return dict(task=task.name, status=status, reason=reason, claimed_complete=claimed, actions=actions,
                decisions=decisions, skill_actions=counts, activations=activations,
                invalid_decisions=invalid_total, events=events,
                supervisor_profile=getattr(supervisor, "profile", "unknown"),
                model_called=bool(getattr(supervisor, "model_called", False)),
                ground_truth_used_for_control=bool(getattr(supervisor, "privileged", False)))
