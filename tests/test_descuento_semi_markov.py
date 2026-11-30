"""Prueba extra: el descuento semi-Markov usa gamma^tau en DQN y en PPO."""

import numpy as np
import pytest
import torch as th
from gymnasium import spaces

from train import ReplayBufferSemiMarkov, RolloutBufferSemiMarkov

GAMMA = 0.99
OBS = spaces.Box(-5, 5, shape=(2,), dtype=np.float32)
ACC = spaces.Discrete(2)


def test_replay_buffer_devuelve_gamma_a_la_tau():
    buffer = ReplayBufferSemiMarkov(10, OBS, ACC, device="cpu", gamma=GAMMA)
    taus = [1, 5, 24]
    for tau in taus:
        o = np.zeros((1, 2), dtype=np.float32)
        buffer.add(o, o, np.array([1]), np.array([0.5]), np.array([False]), [{"tau": tau}])
    muestras = buffer._get_samples(np.arange(3))
    np.testing.assert_allclose(muestras.discounts.numpy().ravel(), GAMMA ** np.array(taus), rtol=1e-6)


def test_target_dqn_con_gamma_a_la_tau():
    """El target de DQN de SB3 es r + (1 - done) * discounts * max Q'; con discounts = gamma^tau."""
    buffer = ReplayBufferSemiMarkov(4, OBS, ACC, device="cpu", gamma=GAMMA)
    o = np.zeros((1, 2), dtype=np.float32)
    buffer.add(o, o, np.array([1]), np.array([2.0]), np.array([False]), [{"tau": 10}])
    m = buffer._get_samples(np.array([0]))
    max_q_siguiente = th.tensor([[3.0]])
    target = m.rewards + (1 - m.dones) * m.discounts * max_q_siguiente
    assert target.item() == pytest.approx(2.0 + GAMMA ** 10 * 3.0, rel=1e-6)


def test_gae_ppo_con_gamma_a_la_tau():
    """Con lambda = 0, la ventaja es r_t + gamma^tau_t V(s_{t+1}) - V(s_t)."""
    buffer = RolloutBufferSemiMarkov(3, OBS, ACC, device="cpu", gamma=GAMMA, gae_lambda=0.0)
    recompensas, valores, taus = [1.0, -0.5, 0.2], [0.3, 0.7, -0.1], [1, 12, 24]
    for r, v in zip(recompensas, valores):
        buffer.add(np.zeros((1, 2), dtype=np.float32), np.array([[1]]), np.array([r]), np.array([False]),
                   th.tensor([v]), th.tensor([0.0]))
    buffer.taus[:, 0] = taus
    ultimo_valor = 0.4
    buffer.compute_returns_and_advantage(th.tensor([ultimo_valor]), np.array([False]))
    siguientes = valores[1:] + [ultimo_valor]
    esperadas = [r + GAMMA ** t * vs - v for r, t, vs, v in zip(recompensas, taus, siguientes, valores)]
    np.testing.assert_allclose(buffer.advantages.ravel(), esperadas, rtol=1e-6)
