"""A synthetic activity-recognition dataset with explicit domain factors (Block F).

WHY THIS EXISTS. Checkpoint F asks for five evaluation splits (Table 11.2):
random-over-frames (leaky), leave-one-session/user/room/orientation-out. Widar3.0
supplies the real version (see io/widar.py). This simulator provides the same
STRUCTURE with known ground truth, so the evaluation harness can be built and
checked before the real data arrives. Numbers obtained on it are simulation
results and must never be reported as Widar3.0 results.

Physics: each body part is a point reflector (Chapter 7). CSI is computed by ray
tracing to each of 3 receive antennas (sim/array_sim.py), then corrupted with
shared clock impairments, estimation noise and irregular packet timing.

Domain factors:
    user        -- motion speed, gesture size, reflectivity
    room        -- link geometry, static reflectors (walls/furniture), noise level
    orientation -- direction the person faces (rotates every gesture)
    session     -- furniture drift (static phase changes), noise, timing jitter
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import INTEL5300_SUBCARRIERS_20MHZ, SUBCARRIER_SPACING, wavelength
from .array_sim import geometry_csi_multi, ula_positions
from .impairments import add_csi_noise, add_impairments, irregular_timestamps

ACTIVITIES = ["empty", "walk", "push_pull", "sweep", "clap", "circle"]
ORIENTATIONS_DEG = [0, 45, 90, 135]

FC = 5.825e9               # Widar3.0 used channel 165
LAM = wavelength(FC)
FS = 200.0                 # nominal packet rate, Hz
DURATION = 6.0             # seconds per recording


@dataclass
class User:
    speed: float = 1.0
    size: float = 1.0
    gain: float = 1.0


@dataclass
class Room:
    p_tx: np.ndarray
    rx_center: np.ndarray
    person_center: np.ndarray
    reflectors: list = field(default_factory=list)
    snr_db: float = 30.0


USERS = [User(0.85, 0.9, 0.8), User(1.0, 1.0, 1.0), User(1.2, 1.15, 1.2)]


def make_rooms(seed: int = 1) -> list[Room]:
    """Three rooms with different link geometry and static multipath."""
    rng = np.random.default_rng(seed)
    specs = [   # (TX, RX centre, person centre, CSI SNR dB) -- commodity CSI is typically 30-40 dB
        (np.array([0.0, 0.0]), np.array([4.0, 0.0]), np.array([2.0, 1.4]), 36.0),
        (np.array([0.0, 0.0]), np.array([3.0, 0.0]), np.array([1.2, 1.2]), 33.0),
        (np.array([0.0, 0.0]), np.array([5.0, 1.0]), np.array([2.8, 2.0]), 38.0),
    ]
    rooms = []
    for p_tx, p_rx, center, snr in specs:
        refl = []
        for _ in range(4):
            pos = rng.uniform([-2, -3], [7, 5])
            refl.append((pos, rng.uniform(0.15, 0.45) * np.exp(1j * rng.uniform(0, 2 * np.pi))))
        rooms.append(Room(p_tx, p_rx, center, refl, snr))
    return rooms


def body_parts(activity: str, t: np.ndarray, center: np.ndarray, facing_deg: float, user: User, rng):
    """Point reflectors [(trajectory (T,2), gain)] for one activity."""
    u = np.array([np.cos(np.deg2rad(facing_deg)), np.sin(np.deg2rad(facing_deg))])  # facing
    v = np.array([-u[1], u[0]])                                                       # lateral
    s, z = user.speed, user.size
    ph = rng.uniform(0, 2 * np.pi)

    def at(offset):  # offset: (T,) along u and (T,) along v
        a, b = offset
        return center[None, :] + a[:, None] * u[None, :] + b[:, None] * v[None, :]

    zero = np.zeros_like(t)
    breathe = 0.0025 * np.sin(2 * np.pi * 0.25 * t + ph)
    torso = (at((breathe, zero)), 1.0)
    hand_gain = 0.6        # hand + forearm; gestures are performed within ~2 m of the link

    if activity == "empty":
        return []
    if activity == "walk":
        f = 0.35 * s
        x = 0.8 * z * np.sin(2 * np.pi * f * t + ph)
        swing = 0.25 * z * np.sin(2 * np.pi * 1.8 * s * t + ph)
        return [(at((x, zero)), 1.0), (at((x + swing, zero + 0.2)), 0.3), (at((x - swing, zero - 0.2)), 0.3)]
    if activity == "push_pull":
        f = 0.8 * s
        x = 0.25 + 0.2 * z * (1 - np.cos(2 * np.pi * f * t + ph)) / 2
        return [torso, (at((x, zero)), hand_gain)]
    if activity == "sweep":
        f = 0.8 * s
        return [torso, (at((zero + 0.3, 0.25 * z * np.sin(2 * np.pi * f * t + ph))), hand_gain)]
    if activity == "clap":
        f = 1.2 * s
        w = 0.05 + 0.15 * z * (1 + np.cos(2 * np.pi * f * t + ph)) / 2
        return [torso, (at((zero + 0.3, w)), hand_gain), (at((zero + 0.3, -w)), hand_gain)]
    if activity == "circle":
        f = 0.9 * s
        r = 0.15 * z
        return [torso, (at((0.3 + r * np.cos(2 * np.pi * f * t + ph), r * np.sin(2 * np.pi * f * t + ph))), hand_gain)]
    raise ValueError(activity)


def simulate_recording(activity: str, room: Room, user: User, facing_deg: float, session: int,
                       rng: np.random.Generator, M: int = 3):
    """One recording: returns (csi (T, 30, M) complex, timestamps (T,))."""
    T_nom = int(DURATION * FS)
    t = irregular_timestamps(T_nom, FS, rng, jitter_frac=0.3, drop_prob=0.03)
    srng = np.random.default_rng(1000 * session + 17)            # session-level drift is shared
    reflectors = [(p, g * np.exp(1j * srng.uniform(-0.6, 0.6))) for p, g in room.reflectors]
    center = room.person_center + rng.uniform(-0.4, 0.4, 2)       # location jitter
    parts = body_parts(activity, t, center, facing_deg, user, rng)
    parts = [(traj, 1.4 * g * user.gain) for traj, g in parts]

    subs = FC + INTEL5300_SUBCARRIERS_20MHZ * SUBCARRIER_SPACING
    rx = ula_positions(room.rx_center, M, LAM / 2)
    if parts:
        H = geometry_csi_multi(room.p_tx, rx, subs, reflectors, parts)
    else:
        H = np.broadcast_to(geometry_csi_multi(room.p_tx, rx, subs, reflectors, []), (t.size, subs.size, M)).copy()

    snr = room.snr_db + srng.uniform(-2, 2)
    H = add_csi_noise(H, snr, rng)
    H = add_impairments(H, rng, delta_std=2.0, N=64, subcarrier_idx=INTEL5300_SUBCARRIERS_20MHZ)
    return H, t


def generate_dataset(seed: int = 0, sessions: int = 2, activities=ACTIVITIES, orientations=ORIENTATIONS_DEG,
                     users=None, rooms=None):
    """Yield dicts {csi, t, label, user, room, orientation, session_id} for every combination."""
    users = USERS if users is None else users
    rooms = make_rooms() if rooms is None else rooms
    rng = np.random.default_rng(seed)
    for ui, user in enumerate(users):
        for ri, room in enumerate(rooms):
            for s in range(sessions):
                session_id = (ui * len(rooms) + ri) * sessions + s
                for oi, facing in enumerate(orientations):
                    for ai, act in enumerate(activities):
                        csi, t = simulate_recording(act, room, user, facing, session_id, rng)
                        yield dict(csi=csi, t=t, label=ai, user=ui, room=ri, orientation=oi, session_id=session_id)
