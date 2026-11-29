"""dagger.policy_success_hold: after the policy's success the expert holds the plug for n steps (as at the end of its
own plan), whatever the score; settings.json records it only when on."""
from types import SimpleNamespace

import torch

from vig_dagger import config as config_module
from vig_dagger import steps
from vig_dagger.config import Paths, collections
from vig_dagger.recording import EXPERT, POLICY
from vig_dagger.workers.dagger import Episode

from .conftest import SWEEP

ARM = torch.tensor([[0.1, 0.5, -0.1, -2.0, 0.3, 3.0, 0.5, 0.04, 0.04]])  # 7 arm joints + 2 fingers


class FakeLog:
    def __init__(self):
        self.controller = POLICY
        self.drivers = []

    @property
    def num_steps(self):
        return len(self.drivers)


class FakeEnv:
    """Success from step `success_at` on (lost at `lose_at` when given); records actions and drivers."""

    def __init__(self, log, success_at, lose_at=None):
        self.log, self.success_at, self.lose_at, self.actions = log, success_at, lose_at, []
        robot = SimpleNamespace(get_qpos=lambda: ARM.clone())
        self.unwrapped = SimpleNamespace(device=torch.device("cpu"), agent=SimpleNamespace(robot=robot))

    def _obs(self):
        return {"agent": {"qpos": ARM.clone()}, "sensor_data": {"cam": {"rgb": torch.zeros(1, 4, 4, 3, dtype=torch.uint8)}}}

    def reset(self, seed=None):
        return self._obs(), {}

    def step(self, action):
        self.actions.append(torch.as_tensor(action).reshape(-1).clone())
        self.log.drivers.append(self.log.controller)
        t = len(self.actions)
        ok = t >= self.success_at and (self.lose_at is None or t < self.lose_at)
        return self._obs(), 0.0, torch.tensor([False]), torch.tensor([t >= 400]), {"success": torch.tensor([ok])}


def _episode(hold, success_at=5, lose_at=None):
    log = FakeLog()
    env = FakeEnv(log, success_at, lose_at)
    policies = SimpleNamespace(device=torch.device("cpu"), factors=[1], cameras=["cam"],
                               denormalize_actions=lambda x: x)
    chunk = torch.full((1, 16, 8), 0.7)
    scorer = lambda *_: SimpleNamespace(value=0.0, details={"seconds": 0.0}, chunks=chunk)  # noqa: E731
    gate = SimpleNamespace(update=lambda v: None, reset=lambda: None, take_count=2)
    args = SimpleNamespace(max_episode_steps=400, chunk_steps=8, policy_success_hold=hold)
    return Episode(env, log, policies, scorer, gate, args), env, log


def test_policy_success_ends_the_episode_without_the_hold():
    ep, env, log = _episode(hold=0)
    assert ep.run(1) == (True, "success_policy")
    assert len(env.actions) == 5 and set(log.drivers) == {POLICY} and ep.hold_steps == 0


def test_policy_success_then_the_experts_hold():
    ep, env, log = _episode(hold=30)
    assert ep.run(1) == (True, "success_policy")
    assert len(env.actions) == 5 + 30 and ep.hold_steps == 30
    assert log.drivers == [POLICY] * 5 + [EXPERT] * 30 and log.controller == POLICY
    hold = torch.stack(env.actions[5:])
    expected = torch.cat([ARM[0, :7], torch.tensor([-1.0])])  # the arm where it is, gripper closed
    assert torch.equal(hold, expected.expand(30, 8))
    assert not ep.scores.get(6) and len(ep.scores) == 5  # the hold is not scored


def test_success_lost_during_the_hold():
    ep, env, _ = _episode(hold=30, lose_at=20)
    assert ep.run(1) == (False, "policy_success_lost_in_hold")


def test_settings_record_the_hold_only_when_on(tmp_path):
    def settings(*extra):
        cfg = config_module.load(SWEEP, [f"work_dir={tmp_path / 'work'}", "dagger.thresholds=[p90]",
                                         "dagger.return_thresholds=[same]", *extra])
        path = Paths.of(cfg).thresholds(0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"vig": {"p90": 0.026}, "frames": 100, "demos": 50, "frame_stride": 4}')
        return steps.dagger_settings(cfg, collections(cfg)[0])

    assert "policy_success_hold" not in settings()  # collections made before the option stay current
    assert settings("dagger.policy_success_hold=30")["policy_success_hold"] == 30
