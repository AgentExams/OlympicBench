"""Public moving baseline. Implement both exchanges in act."""
from olympics.events.relay_4x100m.gait import RunningGait


class SubmittedPolicy(RunningGait):
    def act(self, obs):
        a = super().act(obs)  # Call once, including before the gun.
        # Modify any targets, then set a[43] for grip and a[44] for call.
        return a
