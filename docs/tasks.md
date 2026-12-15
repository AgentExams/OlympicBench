# How a task works

OlympicBench (`1.4.0.dev0`) is a high-fidelity **3D full-body humanoid Olympic physics benchmark** for evaluating **coding agents**. The agent writes a Python controller that makes a Unitree G1 humanoid compete in an Olympic event. The benchmark is built on **MuJoCo** and Google DeepMind's **MuJoCo Menagerie** (`unitree_g1/g1_with_hands.xml`, 43 DoF with Dex3 dexterous hands), packages every event as a **Harbor / Terminal-Bench 4.0 (`schema_version = "1.4"`)** task, and calibrates scores against **event-specific targets**.

**19** events (15 Summer + 4 Winter) · **43**-DoF Unitree G1 · **5** seeds per policy · **3** calibrated baselines per event · **1000** points at the benchmark target

## Task flow

1. The agent receives the event's problem statement (`instruction.md`, with a Chinese version in `instruction.zh.md`), a starter policy and a public evaluator for the nominal seed.
2. It delivers `/app/policy.py` with a class `SubmittedPolicy(AthletePolicy)`. `reset(meta)` is called at the start of each attempt; `act(obs)` is called at the 50 Hz control rate (physics runs at 500 Hz) and returns `meta["action_dim"]` values within `[action_low, action_high]`: 43 joint position targets, plus a release channel (`action[43] > 0.5`) in the four throws, pole vault and curling and a trigger channel in the air pistol.
3. The verifier loads the policy in an isolated subprocess. The policy sees only the `obs` dictionary and `meta`, never MuJoCo's `MjModel` or `MjData`.
4. The verifier runs the policy on nominal seed `0` and four perturbed seeds (`101, 202, 303, 404`). An optional verifier salt changes the perturbations on the nonzero seeds.
5. Under the development rules, the policy passes when at least one valid attempt reaches silver and all five attempts pass the integrity checks. The public evaluator runs just one seed for debugging.

```python
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    def reset(self, meta):
        self.helper = G1StandingHelper(meta)

    def act(self, obs):
        return self.helper.stand_action.copy()  # replace with a controller
```

Next: [Quick start](quickstart.md) · [Harbor task packages](harbor.md) · [Scoring rules](scoring-rules.md) · [Interactive Policy Guide](https://olympicbench.com/policy/) · [Writing a policy](https://olympicbench.com/docs/writing-a-policy/)
