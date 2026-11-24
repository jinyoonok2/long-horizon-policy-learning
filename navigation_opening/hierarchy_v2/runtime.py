"""The supervisor owns phase changes; executors run bounded action prefixes."""
from .contracts import Command, Decision, Limits, StepResult
from .observations import History, decision_packet


def run(goal, observation, supervisor, factories, advance, *, limits=Limits(),
        guard=None, safety_abort=None, event_sink=None):
    """Run one continuous episode. Arrival/success callbacks are not accepted.

    `safety_abort` may only abort, never select a phase or claim completion.
    `advance` returns observations/physical episode limits, not task rewards.
    Ground-truth task scoring belongs after this function returns.
    """
    if set(factories) != {"navigate", "open"}:
        raise ValueError("Provide navigation and opening action factories")
    history = History(limits.history_offsets)
    history.add(observation, 0)
    commands, events = [], []
    actions = decisions = switches = phase_actions = 0
    counts = {"navigate":0, "open":0}
    active = executor = None
    claimed = False
    status, reason = "failed", "decision_budget_exhausted"
    invoke = guard or (lambda callback:callback())

    def emit(event, **values):
        record = dict(event=event, action_count=actions, **values)
        events.append(record)
        if event_sink:
            event_sink(record)

    def cancel():
        nonlocal executor
        if executor is not None:
            invoke(executor.cancel)
            executor = None

    try:
        while decisions < limits.decisions:
            packet = decision_packet(goal, history, active, actions, phase_actions, commands, limits)
            choice = invoke(lambda:supervisor.choose(packet))
            decisions += 1
            if not isinstance(choice, Decision):
                raise ValueError("Supervisor must return a v2 Decision")
            command = choice.command
            commands.append(dict(command=command.value, action_count=actions))
            emit("supervisor_decision", command=command.value, current_skill=active or "idle")
            if command == Command.STOP:
                status, reason = "stopped", "model_requested_stop"
                break
            if command == Command.FINISH:
                if active != "open" or counts["open"] == 0:
                    status, reason = "invalid_decision", "finish_without_opening_execution"
                else:
                    claimed = True
                    status, reason = "claimed_complete", "model_claimed_task_complete"
                break
            requested = command.value if command in (Command.NAVIGATE, Command.OPEN) else active
            if requested is None or (requested == "open" and counts["navigate"] == 0):
                status, reason = "invalid_decision", "task_order_violation"
                break
            if active == "open" and requested == "navigate":
                status, reason = "invalid_decision", "recovery_skill_not_implemented"
                break
            if actions >= limits.total_actions:
                reason = "action_budget_exhausted"
                break
            if requested != active:
                previous = active
                cancel()
                executor = factories[requested]()
                invoke(executor.activate)
                active, phase_actions = requested, 0
                switches += 1
                emit("skill_activated", skill=active, previous=previous or "idle")
            phase_budget = limits.navigation_actions if active == "navigate" else limits.opening_actions
            remaining = min(limits.total_actions-actions, phase_budget-phase_actions)
            if remaining <= 0:
                reason = active + "_action_budget_exhausted"
                break
            chunk = min(limits.actions_per_decision, remaining)
            emit("action_chunk_started", skill=active, maximum_actions=chunk)
            ended = False
            for _ in range(chunk):
                if safety_abort is not None and invoke(safety_abort):
                    status, reason = "aborted", "safety_watchdog_abort"
                    ended = True
                    break
                action = invoke(lambda:executor.action(observation))
                if not isinstance(action, dict) or not action or action.get("done",False):
                    raise ValueError("Executors must supply physical actions, not terminate the task")
                step = advance(action, active)
                if not isinstance(step, StepResult):
                    raise ValueError("advance must return a v2 StepResult")
                observation = step.observation
                actions += 1; phase_actions += 1; counts[active] += 1
                history.add(observation, actions)
                emit("physical_action", skill=active, skill_actions=phase_actions)
                if step.terminated or step.truncated:
                    status, reason = "aborted", "physical_episode_terminated"
                    ended = True
                    break
            emit("action_chunk_finished", skill=active, skill_actions=phase_actions)
            if ended:
                break
            # Always return to the model after the configured chunk, including
            # while an executor internally believes it has reached its goal.
    except Exception as error:
        status, reason = "error", type(error).__name__ + ": " + str(error)
        emit("execution_error", error_type=type(error).__name__, message=str(error))
    finally:
        try:
            cancel()
        except Exception as error:
            status, reason = "error", "executor_cancellation_failed: " + str(error)
            claimed = False
    emit("supervision_finished", status=status, reason=reason, model_claimed_complete=claimed)
    return dict(schema="supervisor_v2_decision", status=status, reason=reason,
        model_claimed_complete=claimed, actions=actions, decisions=decisions,
        skill_actions=counts, activations=switches, events=events,
        phase_completion_source="model_decisions", query_trigger="fixed_action_cadence",
        executor_completion_flags_used=False, ground_truth_completion_used=False,
        supervisor_profile=getattr(supervisor,"profile","unknown"),
        model_called=bool(getattr(supervisor,"model_called",False)),
        task_reset_at_handoff=False)
