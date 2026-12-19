"""Phase 3: energy and trajectories, with answers computed by hand."""
import numpy as np
import pytest

from football_active_rest.energy import metabolic_power, path_energy
from football_active_rest.geometry import time_to_reach
from football_active_rest.player_profile import distance_after, speed_after
from football_active_rest.simulate import RUN, SPRINT, STAY, WALK, action_set, observed_action, reaction_times, simulate_moves, trajectories
from tests.test_geometry import make_state

T = np.linspace(0.0, 2.0, 21)


def one(v0, direction=(1.0, 0.0), target=None, sprint=True, stay=False, reaction=0.0, a0=6.0, vm=8.5, dm=4.3, t=T):
    target = vm if target is None else target
    disp, vel = trajectories(t, np.array(v0, float), np.array([direction], float), [target], [sprint], [stay], [reaction], a0, vm, dm)
    return disp[0], vel[0]


# --- energy ---------------------------------------------------------------------------------------------------------


# TEST: at constant velocity P = 3.6 x 1.29 x v; it grows with positive acceleration; ES is clipped at +-0.45.
def test_metabolic_power():
    assert metabolic_power(5.0, 0.0) == pytest.approx(3.6 * 1.29 * 5.0)
    assert metabolic_power(0.0, 3.0) == 0.0
    acc = np.linspace(0.0, 4.4, 50)
    assert np.all(np.diff(metabolic_power(3.0, acc)) > 0)
    limit = 0.45 * 9.81
    assert metabolic_power(3.0, 7.0) == metabolic_power(3.0, limit) and metabolic_power(3.0, -9.0) == metabolic_power(3.0, -limit)
    es = 0.2  # polynomial by hand
    expected = (155.4 * es**5 - 30.4 * es**4 - 43.3 * es**3 + 46.3 * es**2 + 19.5 * es + 3.6) * np.sqrt(es**2 + 1) * 1.29 * 4.0
    assert metabolic_power(4.0, es * 9.81) == pytest.approx(expected)
    assert np.all(metabolic_power(3.0, np.linspace(-limit, limit, 100)) > 0)


# TEST: the energy of a constant-velocity path is cost x distance; the rest part only counts steps <= 6 km/h;
#   the out-of-domain steps are counted.
def test_path_energy():
    total, walk, clipped = path_energy(np.full((1, 21), 1.0))
    assert total[0] == pytest.approx(3.6 * 1.29 * 2.0) and walk[0] == pytest.approx(total[0]) and clipped[0] == 0
    total, walk, _ = path_energy(np.full(21, 5.0))
    assert total == pytest.approx(3.6 * 1.29 * 10.0) and walk == 0.0
    jump = np.r_[0.0, np.full(20, 2.0)]  # 20 m/s² in the first step
    assert path_energy(jump)[2] == 1


# --- trajectories ------------------------------------------------------------------------------------------------------


# TEST (values from the design): sprint from rest with a0 = 6 and v_max = 8.5: 6.43 m/s and 7.89 m at 2 s; with 0.25 s of
#   reaction, 6.03 m/s and 6.33 m. With a0 = 5 and v_max = 7.5: 5.52 m/s and 6.72 m; with reaction 5.16 m/s and 5.38 m.
@pytest.mark.parametrize("a0,vm,reaction,speed,distance", [(6.0, 8.5, 0.0, 6.43, 7.89), (6.0, 8.5, 0.25, 6.03, 6.33), (5.0, 7.5, 0.0, 5.52, 6.72), (5.0, 7.5, 0.25, 5.16, 5.38)])
def test_sprint_from_rest(a0, vm, reaction, speed, distance):
    disp, vel = one((0.0, 0.0), a0=a0, vm=vm, reaction=reaction)
    assert vel[-1, 0] == pytest.approx(speed, abs=0.01) and disp[-1, 0] == pytest.approx(distance, abs=0.01)
    assert disp[-1, 0] == pytest.approx(distance_after(2.0, 0.0, a0, vm, reaction)) and vel[-1, 0] == pytest.approx(speed_after(2.0, 0.0, a0, vm, reaction))


# TEST: at constant velocity, in its own direction and with that target, the final position is v t.
def test_constant_velocity():
    disp, vel = one((1.5, 0.0), target=1.5, sprint=False)
    assert disp[-1].tolist() == pytest.approx([3.0, 0.0]) and np.allclose(vel[:, 0], 1.5)


# TEST: in the requested direction v_max is never exceeded, when accelerating a <= a0 (1 - v / v_max) and when braking |a| <= d_max; the
#   perpendicular component only brakes, a <= d_max.
@pytest.mark.parametrize("v0", [(0.0, 0.0), (6.0, 0.0), (-4.0, 0.0), (0.0, 5.0), (-3.0, 4.0)])
def test_limits_are_respected(v0):
    t = np.linspace(0.0, 3.0, 3001)
    for target, sprint, stay in ((8.5, True, False), (1.67, False, False), (0.0, False, True)):
        _, vel = one(v0, target=target, sprint=sprint, stay=stay, t=t)
        acc = np.diff(vel, axis=0) / np.diff(t)[:, None]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        along, across = acc[:, 0], acc[:, 1]  # the requested direction is +x
        if stay:
            assert np.all(np.hypot(along, across) <= 4.3 + 1e-6)
            continue
        assert vel[:, 0].max() <= max(8.5, vel[0, 0]) + 1e-9 and speed.max() <= max(8.5, speed[0]) + max(0.0, abs(v0[1])) + 1e-9
        assert np.all(np.abs(along) <= np.maximum(4.3, 6.0 * (1 - np.clip(vel[:-1, 0], 0.0, 8.5) / 8.5)) + 1e-2)
        assert np.all(np.abs(across) <= 4.3 + 1e-6) and np.all(np.abs(np.diff(np.abs(vel[:, 1]))) >= -1e-12)
        assert np.all(np.diff(np.abs(vel[:, 1])) <= 1e-12)


# TEST: in line with the direction, the time to cover the distance is that of `time_to_reach` (tailwind and headwind).
@pytest.mark.parametrize("u0", [3.0, 0.0, -3.0])
def test_matches_time_to_reach(u0):
    t = np.linspace(0.0, 3.0, 3001)
    disp, _ = one((u0, 0.0), t=t)
    reached = t[np.argmax(disp[:, 0] >= 6.0)]
    assert reached == pytest.approx(time_to_reach(6.0, u0, 6.0, 8.5, 4.3), abs=2e-3)


# TEST: reversing 180° at high speed takes longer than continuing; changing by 90° advances like starting from rest (the old
#   velocity does not help) and inertia pushes sideways until braking; staying brakes.
def test_turning_costs_time_and_stay_brakes():
    forward = one((6.0, 0.0))[0][-1, 0]
    disp, vel = one((6.0, 0.0), direction=(0.0, 1.0))
    side = disp[-1, 1]
    back = -one((6.0, 0.0), direction=(-1.0, 0.0))[0][-1, 0]
    assert forward > side > back
    assert side == pytest.approx(distance_after(2.0, 0.0, 6.0, 8.5)) and disp[-1, 0] == pytest.approx(6.0**2 / (2 * 4.3)) and vel[-1, 0] == pytest.approx(0.0)
    disp, vel = one((4.3, 0.0), target=0.0, sprint=False, stay=True)
    assert np.allclose(vel[-1], 0.0) and disp[-1, 0] == pytest.approx(4.3**2 / (2 * 4.3))
    disp, vel = one((5.0, 0.0), target=1.5, sprint=False)  # brake down to the target
    assert vel[-1, 0] == pytest.approx(1.5) and disp[-1, 0] < 10.0


# TEST: 25 actions, relative to the opponent's goal (0° = straight ahead, wherever one is); the rest ones are stay and walk.
def test_action_set_and_directions():
    kinds, angles = action_set()
    assert len(kinds) == 25 and (kinds == STAY).sum() == 1 and all((kinds == k).sum() == 8 for k in (WALK, RUN, SPRINT))
    s = make_state([(10.0, 20.0)], [(30.0, 0.0)])
    m = simulate_moves(s, 0)
    assert m.is_rest.sum() == 9
    ahead = np.flatnonzero((m.kind == SPRINT) & (m.angle == 0))[0]
    to_goal = np.array([52.5 - 10.0, -20.0])
    moved = np.array([m.x[ahead] - 10.0, m.y[ahead] - 20.0])
    assert moved @ to_goal / (np.linalg.norm(moved) * np.linalg.norm(to_goal)) == pytest.approx(1.0)
    assert m.x[0] == 10.0 and m.energy[0] == 0.0  # standing still and staying
    assert m.energy[ahead] > m.energy[np.flatnonzero((m.kind == WALK) & (m.angle == 0))[0]] > 0


# TEST: no reaction when the action is what the player already does (same intensity and direction); with reaction if one of them changes.
def test_reaction_only_when_something_changes():
    kinds, angles = action_set()
    d = np.column_stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))])
    still = reaction_times((0.1, 0.0), 8.5, kinds, d)
    assert still[0] == 0.0 and np.all(still[1:] == 0.25)
    walking = reaction_times((1.2, 0.0), 8.5, kinds, d)
    free = np.flatnonzero(walking == 0.0)
    assert free.tolist() == [int(np.flatnonzero((kinds == WALK) & (angles == 0))[0])]
    assert np.all(reaction_times((7.0, 0.0), 8.5, kinds, d)[kinds == RUN] == 0.25)


# TEST: the reach grows with the profile and the destination never leaves the pitch.
def test_destinations_stay_on_the_pitch():
    s = make_state([(52.0, 33.5, 5.0, 3.0)], [(0.0, 0.0)])
    m = simulate_moves(s, 0)
    assert np.abs(m.x).max() <= 52.5 and np.abs(m.y).max() <= 34.0 and np.abs(m.path[..., 0]).max() <= 52.5
    fast, slow = simulate_moves(make_state([(0, 0)], [(20, 0)], v_max=9.0, a0=6.5), 0), simulate_moves(make_state([(0, 0)], [(20, 0)], v_max=7.0, a0=4.5), 0)
    sprint = fast.kind == SPRINT
    assert np.all(np.hypot(fast.x, fast.y)[sprint] > np.hypot(slow.x, slow.y)[sprint])


# TEST: the observed action is the one with the closest destination.
def test_observed_action():
    m = simulate_moves(make_state([(0.0, 0.0)], [(20.0, 0.0)]), 0)
    for k in (0, 3, 17):
        assert observed_action(m.x, m.y, m.x[k] + 0.01, m.y[k]) == k
