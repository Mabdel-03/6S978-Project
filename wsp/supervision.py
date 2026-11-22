"""Pure policy for budget deadlines and controller/job liveness."""


def termination_reason(*, current_time, deadline, heartbeat_time, remote_job_active=False):
    if current_time > deadline:
        return "watchdog: hard spending deadline"
    if current_time - heartbeat_time > 900 and not remote_job_active:
        return "watchdog: stale controller heartbeat and no verified active job"
    return None
