"""Post-run scoring only; never imported by the runtime or supervisors."""


def score(result, native_success, opening_fraction, *, ever_success=None):
    claimed = bool(result["claimed_complete"])
    used = result["activations"]
    technical = result["status"] == "error"
    return dict(claimed_complete=claimed, native_success=bool(native_success),
                opening_fraction=float(opening_fraction), technical_error=technical,
                false_finish=claimed and not native_success,
                missed_finish=bool(native_success and not claimed and not technical),
                full_success=bool(claimed and native_success and used.get("navigate", 0) and used.get("open", 0)),
                recovered_success=bool(claimed and native_success and used.get("recover", 0)),
                recoveries=int(used.get("recover", 0)), invalid_decisions=result["invalid_decisions"],
                ever_success=None if ever_success is None else bool(ever_success))
