"""Reproducible cooperative Q-learning racing demonstration.

This is a small road-frame MDP approximation, not vehicle-dynamics software.
No trajectory, reward, lap time, or improvement is scripted by training age.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import heapq
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {"green": "#49df9b", "red": "#ff6578", "blue": "#63aaff"}
BG, CARD, TEXT, MUTED = "#091321", "#111f30", "#edf3fa", "#94a7bc"
# Five discrete steering commands crossed with three speed commands.
ACTIONS = [(steer, speed) for speed in (6., 10., 14.) for steer in (-2, -1, 0, 1, 2)]
N_STATES = 5 * 5 * 7  # current turn, next turn, road offset


@dataclass
class Config:
    seed: int = 42
    expert_laps: int = 10
    comparison_laps: int = 10
    segments: int = 180
    alpha: float = 0.16
    gamma: float = 0.90
    replay_updates: int = 24
    share_every_steps: int = 12
    share_fraction: float = 0.60
    share_batch: int = 60
    expert_epsilon_start: float = 0.80
    learner_epsilon_start: float = 0.70
    epsilon_end: float = 0.04
    recovery_seconds: float = 2.5
    max_speed_mps: float = 10.0
    max_extra_expert_laps: int = 40
    expert_max_crashes: int = 2
    fps: int = 30
    playback_speed: float = 4.0
    video_size: tuple = (1920, 1080)
    live_every_steps: int = 90

    def validate(self):
        assert self.expert_laps >= 1 and self.comparison_laps >= 1
        assert self.segments >= 30 and self.replay_updates >= 1
        assert 0 <= self.share_fraction <= 1
        assert self.share_every_steps > 0 and self.share_batch > 0
        assert 0 < self.alpha <= 1 and 0 <= self.gamma < 1
        assert 0 <= self.epsilon_end <= min(self.expert_epsilon_start, self.learner_epsilon_start) <= 1
        assert self.playback_speed > 0 and self.fps > 0
        assert self.max_extra_expert_laps >= 0 and self.expert_max_crashes >= 0
        assert self.recovery_seconds >= 0 and self.live_every_steps > 0
        assert math.isfinite(self.max_speed_mps) and self.max_speed_mps > 0
        assert all(v > 0 and v % 2 == 0 for v in self.video_size)


class Track:
    """Smooth closed short circuit. Geometry is fixed before learning starts."""
    def __init__(self, n=180):
        # Periodic Catmull-Rom spline through an original circuit layout.
        anchors = np.array([[0, 13], [12, 1], [55, 0], [77, 10], [78, 27],
                            [60, 34], [55, 19], [38, 20], [38, 43],
                            [62, 49], [65, 66], [44, 75], [12, 71], [-4, 52], [-6, 30]], float)
        dense = []
        for i in range(len(anchors)):
            p0, p1, p2, p3 = [anchors[k % len(anchors)] for k in (i-1, i, i+1, i+2)]
            for t in np.linspace(0, 1, 80, endpoint=False):
                dense.append(.5 * (2*p1 + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t*t
                                    + (-p0+3*p1-3*p2+p3)*t*t*t))
        dense = np.array(dense + [dense[0]])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        sample = np.linspace(0, arc[-1], n, endpoint=False)
        self.xy = np.column_stack([np.interp(sample, arc, dense[:, j]) for j in (0, 1)])
        self.n = n
        self.ds = float(arc[-1]/n)
        self.length = self.ds*n
        tangent = np.roll(self.xy, -1, axis=0) - np.roll(self.xy, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangent = tangent
        self.normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        cross = tangent[:, 0]*np.roll(tangent, -1, axis=0)[:, 1] - tangent[:, 1]*np.roll(tangent, -1, axis=0)[:, 0]
        curvature = np.arcsin(np.clip(cross, -1, 1))/self.ds
        self.turn = (np.sign(curvature) * np.where(abs(curvature) > .060, 2,
                                      np.where(abs(curvature) > .020, 1, 0))).astype(int)

    def position(self, segment, offset):
        i = int(segment) % self.n
        # The two lane centers are offset -2 and +2, 3.2 metres apart.
        return self.xy[i] + self.normal[i] * float(offset) * .8

    def state(self, segment, offset):
        i = int(segment) % self.n
        return int(((self.turn[i]+2)*5 + self.turn[(i+1) % self.n]+2)*7 + int(offset)+3)


class Agent:
    def __init__(self, seed, cfg, q=None):
        self.cfg = cfg
        self.q = np.zeros((N_STATES, len(ACTIONS)), float) if q is None else q.copy()
        self.rng = np.random.default_rng(seed)
        # Separate streams keep exploration randomness independent of replay source.
        self.replay_rng = np.random.default_rng(seed+100000)
        self.own = []
        self.shared = []
        self.updates = 0
        self.shared_updates = 0
        self.received = 0

    def action(self, state, epsilon):
        # Draw a fixed count of random numbers per decision in both conditions.
        explore, tie = self.rng.random(2)
        random_action = int(self.rng.integers(len(ACTIONS)))
        if explore < epsilon:
            return random_action
        row = self.q[state]
        if epsilon == 0.:
            return int(np.argmax(row))
        candidates = np.flatnonzero(row >= row.max()-1e-10)
        return int(candidates[min(int(tie*len(candidates)), len(candidates)-1)])

    def update(self, tr, shared=False):
        s, a, r, ns, done = tr
        target = r + self.cfg.gamma * (0. if done else float(self.q[ns].max()))
        self.q[s, a] += self.cfg.alpha*(target-self.q[s, a])
        self.updates += 1
        self.shared_updates += int(shared)

    def learn(self, tr, sharing=False):
        self.own.append(tr)
        self.update(tr)
        # Equal total TD updates in both conditions. Shared data REPLACES own replay.
        for _ in range(self.cfg.replay_updates):
            u, v = self.replay_rng.random(2)
            use_shared = bool(sharing and self.shared and u < self.cfg.share_fraction)
            pool = self.shared if use_shared else self.own
            idx = min(int(v*len(pool)), len(pool)-1)
            self.update(pool[idx], use_shared)

    def receive(self, transitions):
        self.shared.extend(transitions)
        self.received += len(transitions)
        if len(self.shared) > 20000:
            self.shared = self.shared[-20000:]

    def digest(self):
        return hashlib.sha256(self.q.tobytes()).hexdigest()


def epsilon_for(step, total, start, end):
    return float(start * (end/start) ** min(step/max(total-1, 1), 1.)) if start else 0.


def transition(track, cfg, segment, offset, action):
    """Environment equations never use lap, model age, identity, or sharing flag.

    A spatial step advances one track section. Steering changes lateral offset;
    speed-dependent outward drift makes tight turns harder at high speed.
    Off-road events incur a recovery wait and recenter at the reached section.
    """
    steer, speed = ACTIONS[action]
    speed = min(speed, cfg.max_speed_mps)
    speed_level = 1 if speed <= 6. else (2 if speed <= 10. else 3)
    turn = int(track.turn[segment % track.n])
    drift = -int(np.sign(turn) * math.floor(abs(turn)*speed_level/2 + .5))
    raw_offset = int(offset+steer+drift)
    crash = abs(raw_offset) > 3
    # A lane controller converts steering requests into one of two lane centers.
    # Boundary mistakes recover in the current lane, never on top of another car.
    new_offset = (-2 if offset < 0 else 2) if crash else (
        -2 if raw_offset < 0 or (raw_offset == 0 and steer < 0) else 2)
    next_segment = (segment+1) % track.n
    distance = max(track.ds, float(np.linalg.norm(
        track.position(next_segment, new_offset)-track.position(segment, offset))))
    drive_dt = distance/speed
    elapsed = drive_dt + (cfg.recovery_seconds if crash else 0.)
    # Dense measured penalty, plus a fixed boundary-event penalty. Higher is better.
    reward = -drive_dt - .025*new_offset**2 - (5.0 if crash else 0.)
    return next_segment, new_offset, float(reward), float(elapsed), bool(crash), float(drive_dt)


class RunLog:
    def __init__(self, label, cars, laps, track):
        self.label, self.cars, self.laps, self.track = label, list(cars), laps, track
        self.events = {c: [] for c in cars}
        self.metrics = []
        self.messages = []
        self.evaluations = []
        self.initial = {}
        self.budgets = {}
        self.traffic = False
        self.training_laps = None
        self.grid = {c: (0, -2) for c in cars}
        self.pending = {}

    @property
    def duration(self):
        return max((v[-1]['t1'] for v in self.events.values() if v), default=0.)

    def rows(self, car):
        return [r for r in self.metrics if r['car'] == car]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder/'laps.csv', self.metrics)
        write_csv(folder/'messages.csv', self.messages)
        write_csv(folder/'evaluation.csv', self.evaluations)
        for car in self.cars:
            write_csv(folder/f'{car}_telemetry.csv', self.events[car])
        (folder/'audit.json').write_text(json.dumps({
            'label': self.label, 'duration_s': self.duration, 'initial_model_hashes': self.initial,
            'budgets': self.budgets, 'traffic': self.traffic, 'starting_grid': self.grid,
            'green_training_laps': self.training_laps}, indent=2), encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        path.write_text('', encoding='utf-8')


def evaluate(track, cfg, q, seed=9000):
    """Greedy, one-lap, no learning, no replay, independent RNG."""
    agent = Agent(seed, cfg, q)
    segment = crashes = 0
    offset = -2
    elapsed = reward = 0.
    for _ in range(track.n):
        s = track.state(segment, offset)
        a = agent.action(s, 0.)
        segment, offset, r, dt, crash, _ = transition(track, cfg, segment, offset, a)
        reward += r
        elapsed += dt
        crashes += int(crash)
    return {'reward': reward, 'lap_time_s': elapsed, 'crashes': crashes}


def run_session(track, cfg, agents, laps, label, sharing=False, archive=None,
                live_callback=None, expert_training=False, traffic=False):
    """Causal event queue. Messages contain ONLY already-completed experiences.

    Green is a frozen reference in comparisons, red and blue update online.
    During expert training only green exists and learns from its own experience.
    """
    cfg.validate()
    cars = list(agents)
    log = RunLog(label, cars, laps, track)
    log.traffic = traffic
    log.grid = {c: ((-3*i) % track.n, -2 if i % 2 == 0 else 2)
                if traffic else (0, -2) for i, c in enumerate(cars)}
    if archive is not None:
        log.training_laps = len(archive) // track.n
    log.initial = {c: agents[c].digest() for c in cars}
    total = laps*track.n
    states = {c: {'segment': log.grid[c][0], 'offset': log.grid[c][1], 'steps': 0, 'reward': 0., 'crashes': 0,
                  'lap_start': 0., 'lap_reward': 0., 'lap_crashes': 0} for c in cars}
    queue, counter = [], 0
    reservations, requests = {}, {}
    share_rng = np.random.default_rng(cfg.seed+80000)
    published = set()
    archive = [] if archive is None else archive

    def free_path(car, next_segment, lane):
        """Reserve both lanes during a lane change and keep a full segment gap.

        Stationary cars occupy their current cell. A moving car reserves its
        entire swept maneuver until completion, including any recovery wait.
        """
        st = states[car]
        segments = (st['segment'], next_segment)
        lanes = {st['offset'], lane}
        for other, other_state in states.items():
            if other == car:
                continue
            if other_state['steps'] >= total:
                # Leave room to begin the pass before reaching the stopped car,
                # including on coarse tracks whose sections are several metres.
                ahead = (other_state['segment']-next_segment) % track.n
                if lane == other_state['offset'] and ahead <= 1:
                    return False
                # Finished cars remain on the road. Check the closest point of
                # the complete lane-change path against their stopped position.
                # This permits a diagonal pass while preserving body clearance.
                p0 = track.position(st['segment'], st['offset'])
                p1 = track.position(next_segment, lane)
                stopped = track.position(other_state['segment'], other_state['offset'])
                delta = p1-p0
                fraction = float(np.clip(np.dot(stopped-p0, delta)/np.dot(delta, delta), 0., 1.))
                if np.linalg.norm(p0+fraction*delta-stopped) < 3.0:
                    return False
                continue
            other_segments, other_lanes = reservations.get(
                other, ((other_state['segment'],), {other_state['offset']}))
            if lanes.isdisjoint(other_lanes):
                continue
            if any(min((a-b) % track.n, (b-a) % track.n) < 2
                   for a in segments for b in other_segments):
                return False
        return True

    def launch(car, now):
        nonlocal counter
        st, agent = states[car], agents[car]
        if st['steps'] >= total:
            return
        trained = car == 'green' and not expert_training
        start = cfg.expert_epsilon_start if expert_training else cfg.learner_epsilon_start
        eps = 0. if trained else epsilon_for(st['steps'], total, start, cfg.epsilon_end)
        s = track.state(st['segment'], st['offset'])
        if car not in requests:
            requests[car] = (agent.action(s, eps), now)
        a, requested_at = requests[car]
        ns_seg, ns_off, r, dt, crash, drive_dt = transition(track, cfg, st['segment'], st['offset'], a)
        if traffic:
            # Prefer the policy's lane, then try the other lane to pass a blocker.
            # Stop in the lane already occupied on the final approach. Finishing
            # never triggers a lane switch, repositioning, or heading change.
            choices = (st['offset'],) if st['steps']+1 == total else (ns_off, -ns_off)
            if st['steps']+1 < total and ns_off == st['offset']:
                close_leader = any(other != car and other_state['offset'] == st['offset']
                                   and 0 < (other_state['segment']-st['segment']) % track.n <= 3
                                   for other, other_state in states.items())
                if close_leader:
                    # Begin a pass while there is still room for a whole maneuver.
                    choices = (-ns_off, ns_off)
            lane = next((lane for lane in choices
                         if free_path(car, ns_seg, lane)), None)
            if lane is None:
                # Retry after the next completion; waiting draws no new action
                # and consumes no extra learner updates.
                ends = [item[0] for item in queue if item[4] is not None]
                if not ends:
                    raise RuntimeError(f'Traffic deadlock: no vehicle can advance. {states}')
                heapq.heappush(queue, (min(ends), counter, car, None, None))
                counter += 1
                return
            ns_off = lane
            reservations[car] = ((st['segment'], ns_seg), {st['offset'], ns_off})
            # A diagonal lane change is longer than a forward-only section.
            # Time the actual accepted path so passing cannot bypass the cap.
            distance = max(track.ds, float(np.linalg.norm(
                track.position(ns_seg, ns_off)-track.position(st['segment'], st['offset']))))
            actual_drive_dt = distance/min(ACTIONS[a][1], cfg.max_speed_mps)
            r += drive_dt-actual_drive_dt
            drive_dt = actual_drive_dt
            dt = drive_dt + (cfg.recovery_seconds if crash else 0.)
        wait = now-requested_at
        r -= wait
        requests.pop(car)
        done = (st['steps']+1) % track.n == 0
        tr = (s, a, r, track.state(ns_seg, ns_off), done)
        event = {'car': car, 't0': requested_at, 't1': now+dt, 'drive_start': now,
                 'traffic_wait_s': wait, 'drive_dt': drive_dt,
                 'step': st['steps']+1, 'segment': st['segment'], 'next_segment': ns_seg,
                 'offset': st['offset'], 'next_offset': ns_off, 'action': a,
                 'speed_mps': min(ACTIONS[a][1], cfg.max_speed_mps),
                 'reward': r, 'crash': int(crash), 'epsilon': eps}
        log.pending[car] = event
        heapq.heappush(queue, (now+dt, counter, car, event, tr))
        counter += 1

    def publish(car, now):
        sender = agents[car]
        # The green archive contains past expert-training transitions, not future race data.
        pool = list(archive) + sender.own if car == 'green' else sender.own[-240:]
        if not pool:
            return
        k = min(cfg.share_batch, len(pool))
        indices = share_rng.choice(len(pool), size=k, replace=False)
        payload = [pool[int(i)] for i in indices]
        for recipient in cars:
            if recipient != car:
                agents[recipient].receive(payload)
                log.messages.append({'time_s': now, 'sender': car, 'recipient': recipient,
                                     'transitions': k, 'source': 'past_expert_and_live' if car == 'green' else 'live_only'})

    for car in cars:
        launch(car, 0.)
    completed = 0
    while queue:
        now, _, car, event, tr = heapq.heappop(queue)
        if tr is None:
            launch(car, now)
            continue
        reservations.pop(car, None)
        log.pending.pop(car, None)
        agent, st = agents[car], states[car]
        frozen = car == 'green' and not expert_training
        if frozen:
            agent.own.append(tr)
        else:
            agent.learn(tr, sharing)
        st['steps'] += 1
        st['segment'], st['offset'] = event['next_segment'], event['next_offset']
        st['reward'] += event['reward']
        st['crashes'] += event['crash']
        st['lap_reward'] += event['reward']
        st['lap_crashes'] += event['crash']
        event['cumulative_reward'] = st['reward']
        event['cumulative_crashes'] = st['crashes']
        log.events[car].append(event)
        completed += 1
        if sharing and st['steps'] % cfg.share_every_steps == 0:
            publish(car, now)
        if sharing and car != 'green':
            # Mentor remains available after its car finishes. This periodically sends
            # only its existing archive, so faster finishing does not stop teaching.
            finished_green = states.get('green', {}).get('steps', 0) >= total
            token = (car, st['steps']//cfg.share_every_steps)
            if finished_green and st['steps'] % cfg.share_every_steps == 0 and token not in published:
                publish('green', now)
                published.add(token)
        if tr[-1]:
            lap = st['steps']//track.n
            log.metrics.append({'condition': label, 'car': car, 'lap': lap, 'end_time_s': now,
                                'reward': st['lap_reward'], 'lap_time_s': now-st['lap_start'],
                                'crashes': st['lap_crashes'], 'epsilon': event['epsilon'],
                                'own_steps': st['steps'], 'td_updates': agent.updates,
                                'shared_updates': agent.shared_updates, 'received': agent.received})
            # A separate diagnostic rollout never changes training models or randomness.
            val = evaluate(track, cfg, agent.q)
            log.evaluations.append({'condition': label, 'car': car, 'after_lap': lap,
                                    'end_time_s': now, **val})
            st['lap_start'], st['lap_reward'], st['lap_crashes'] = now, 0., 0
            # Keep the occupied lane across lap boundaries; no teleport to center.
        if live_callback and (completed % cfg.live_every_steps == 0 or tr[-1]):
            live_callback(log, now)
        launch(car, now)
    for car, agent in agents.items():
        log.budgets[car] = {'environment_steps': total, 'td_updates': agent.updates,
                            'shared_updates': agent.shared_updates, 'received': agent.received,
                            'final_model_hash': agent.digest()}
    return log


def train_expert(track, cfg, out_dir, live_callback=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expert = Agent(cfg.seed+1, cfg)
    before = evaluate(track, cfg, expert.q)
    initial = run_session(track, cfg, {'green': expert}, cfg.expert_laps,
                          'Green training', live_callback=live_callback, expert_training=True)
    initial.save(out_dir/'expert_initial')
    np.savez_compressed(out_dir/'green_after_requested_laps.npz', q=expert.q)
    extra_logs = []
    after = evaluate(track, cfg, expert.q)
    extra = 0
    while after['crashes'] > cfg.expert_max_crashes and extra < cfg.max_extra_expert_laps:
        n = min(5, cfg.max_extra_expert_laps-extra)
        # Continued practice is explicit and saved separately from the initial budget.
        low_explore = Config(**{**asdict(cfg), 'expert_epsilon_start': max(.12,cfg.epsilon_end)})
        more = run_session(track, low_explore, {'green': expert}, n,
                           f'Extra expert practice {extra+1}-{extra+n}', expert_training=True,
                           live_callback=live_callback)
        extra_logs.append(more)
        more.save(out_dir/f'expert_extra_{extra+1:02d}')
        extra += n
        after = evaluate(track, cfg, expert.q)
    report = {'before': before, 'after': after, 'requested_laps': cfg.expert_laps,
              'extra_practice_laps': extra, 'total_practice_laps': cfg.expert_laps+extra,
              'ready': after['crashes'] <= cfg.expert_max_crashes,
              'readiness_rule': f'greedy one-lap boundary events <= {cfg.expert_max_crashes}'}
    np.savez_compressed(out_dir/'green_expert.npz', q=expert.q,
                        archive=np.asarray(expert.own, dtype=float))
    (out_dir/'expert_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return expert, initial, extra_logs, report


def compare(track, cfg, expert, out_dir, live_callback=None):
    out_dir = Path(out_dir)
    results, models = {}, {}
    for sharing, key in ((False, 'no_sharing'), (True, 'sharing')):
        # Identical initialization and exploration/replay RNG seed for each matched car.
        agents = {c: Agent(cfg.seed+i+10, cfg, expert.q if c == 'green' else None)
                  for i, c in enumerate(COLORS)}
        title = 'With knowledge sharing' if sharing else 'Without knowledge sharing'
        log = run_session(track, cfg, agents, cfg.comparison_laps, title,
                          sharing=sharing, archive=expert.own, live_callback=live_callback,
                          traffic=True)
        log.save(out_dir/key)
        for car, agent in agents.items():
            np.savez_compressed(out_dir/key/f'{car}_final.npz', q=agent.q)
        results[key], models[key] = log, agents
    a, b = results['no_sharing'], results['sharing']
    for car in COLORS:
        assert a.initial[car] == b.initial[car], 'Mismatched starting models'
        assert a.budgets[car]['environment_steps'] == b.budgets[car]['environment_steps']
        assert a.budgets[car]['td_updates'] == b.budgets[car]['td_updates']
    assert models['no_sharing']['green'].digest() == expert.digest() == models['sharing']['green'].digest()
    assert not a.messages
    assert all(a.budgets[c]['shared_updates'] == 0 for c in COLORS)
    report = {'matched_initial_models': True, 'matched_own_step_and_td_budgets': True,
              'frozen_green_policy': True, 'matched_starting_grid': a.grid == b.grid,
              'identical_frozen_green_trajectory': a.events['green'] == b.events['green'],
              'no_sharing_messages': len(a.messages),
              'sharing_messages': len(b.messages), 'expert_archive_size': len(expert.own),
              'note': 'Shared condition has extra prior information, not extra learner TD updates. '
                      'Two-lane reservation controller provides passing and following. '
                      'Traffic can change green travel times despite its frozen policy. '
                      'Traffic is not part of the Q-table observation; greedy evaluation is solo.'}
    (out_dir/'fairness_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return results, models


def summary_rows(results):
    rows = []
    for key, log in results.items():
        for car in log.cars:
            r = log.rows(car)
            ev = [e for e in log.evaluations if e['car'] == car]
            rows.append({'condition': key, 'car': car,
                         'first_lap_reward': r[0]['reward'], 'last_lap_reward': r[-1]['reward'],
                         'total_boundary_events': sum(x['crashes'] for x in r),
                         'mean_lap_time_s': float(np.mean([x['lap_time_s'] for x in r])),
                         'last_greedy_lap_time_s': ev[-1]['lap_time_s'],
                         'last_greedy_boundary_events': ev[-1]['crashes']})
    return rows


@lru_cache(None)
def font(size, bold=False):
    names = ([r'C:\Windows\Fonts\segoeuib.ttf', 'DejaVuSans-Bold.ttf'] if bold else
             [r'C:\Windows\Fonts\segoeui.ttf', 'DejaVuSans.ttf'])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def label(draw, xy, text, size=20, color=TEXT, bold=False, anchor=None):
    draw.text(xy, str(text), font=font(size, bold), fill=color, anchor=anchor)


class Renderer:
    """Crisp vector-like Pillow rendering. Playback reconstructs recorded decisions."""
    W, H = 960, 1080
    VISUAL_ENLARGEMENT = 1.30

    def __init__(self, track):
        self.track = track
        lo, hi = track.xy.min(0), track.xy.max(0)
        self.scale = min(800/(hi[0]-lo[0]), 420/(hi[1]-lo[1]))
        self.road_width = round(6.4*self.scale*1.2*self.VISUAL_ENLARGEMENT)
        # Widen horizontally while retaining the existing height and box.
        available_width = (938-22)-48-(self.road_width+13)
        horizontal = min(1.2*self.VISUAL_ENLARGEMENT,
                         available_width/((hi[0]-lo[0])*self.scale))
        self.stretch = np.array([horizontal, 1.0])
        self.center = (lo+hi)/2
        self.screen_center = np.array([480., 550.])
        self.base = self._background()

    def screen(self, xy):
        return (np.asarray(xy)-self.center)*self.scale*self.stretch + self.screen_center

    def _background(self):
        im = Image.new('RGB', (self.W, self.H), BG)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((22, 302, 938, 802), 24, fill='#102333', outline='#243b4e', width=2)
        for x in range(42, 930, 32):
            for y in range(322, 790, 32):
                d.ellipse((x, y, x+1, y+1), fill='#21394a')
        points = self.screen(self.track.xy)
        closed = [tuple(v) for v in points] + [tuple(points[0])]
        road = self.road_width
        d.line(closed, fill='#415066', width=road+13, joint='curve')
        for i in range(self.track.n):
            d.line([tuple(points[i]), tuple(points[(i+1) % self.track.n])],
                   fill='#e2e8f0' if i//3 % 2 else '#df6a79', width=road+7)
        d.line(closed, fill='#283649', width=road, joint='curve')
        # Dashed white lane divider. Dash spacing is measured along the road.
        for distance in np.arange(0., self.track.length, 5.0):
            dash = []
            for s in np.linspace(distance, min(distance+2.7, self.track.length), 6):
                section = s/self.track.ds
                i, f = int(section) % self.track.n, section % 1
                dash.append(tuple(points[i]*(1-f)+points[(i+1) % self.track.n]*f))
            d.line(dash, fill='#f5f7fa', width=2)
        p = points[0]
        tangent = self.track.tangent[0]*self.stretch
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        half_cells = int(math.ceil(road/6))
        for j in range(-half_cells, half_cells):
            for k in range(2):
                q = p+normal*j*3+tangent*k*3
                d.polygon([tuple(q+normal*a+tangent*b) for a, b in [(0,0),(3,0),(3,3),(0,3)]],
                          fill='#f4f7fb' if (j+k) % 2 else '#07111e')
        return im

    def car(self, canvas, pos, angle, color, name, crashing=False):
        tile = Image.new('RGBA', (72, 72), (0,0,0,0))
        d = ImageDraw.Draw(tile)
        if crashing:
            d.ellipse((6, 6, 66, 66), outline='#ffbf69', width=3)
        d.rounded_rectangle((20, 21, 54, 54), 10, fill=(0,0,0,90))
        for box in [(19,21,27,31),(45,21,53,31),(19,43,27,53),(45,43,53,53)]:
            d.rounded_rectangle(box, 2, fill='#060b12')
        d.rounded_rectangle((25, 15, 47, 57), 7, fill=color, outline='#e8f3ff', width=1)
        d.polygon([(29,27),(43,27),(44,36),(28,36)], fill='#12293c')
        d.rectangle((29,44,43,49), fill='#19344a')
        d.line((27,20,32,20), fill='#fff3cc', width=3)
        d.line((40,20,45,20), fill='#fff3cc', width=3)
        d.line((28,53,33,53), fill='#d73555', width=2)
        d.line((39,53,44,53), fill='#d73555', width=2)
        # The sprite points up; convert to the recorded screen-space heading.
        tile = tile.rotate(-math.degrees(angle)-90, resample=Image.Resampling.BICUBIC)
        # Match sprite size to lane width and the controller's clearance.
        size = round(max(17, int(min(4.0, self.track.ds*1.6)*self.scale*1.2))*self.VISUAL_ENLARGEMENT)
        tile = tile.resize((size,size),Image.Resampling.LANCZOS)
        canvas.paste(tile, (int(pos[0])-size//2, int(pos[1])-size//2), tile)

    def snapshot(self, log, car, now):
        events = log.events[car]
        if car in log.pending:
            events = events + [log.pending[car]]
        if not events:
            segment, offset = log.grid[car]
            return {'pos': self.screen(self.track.position(segment, offset)),
                    'angle': math.atan2(*self.track.tangent[segment][::-1]),
                    'lap': 1, 'crashes': 0, 'reward': 0., 'done': False,
                    'speed': 0., 'crashing': False, 'step': 0}
        starts = [e['t0'] for e in events]
        idx = max(0, bisect.bisect_right(starts, now)-1)
        e = events[idx]
        p0 = self.track.position(e['segment'], e['offset'])
        p1 = self.track.position(e['next_segment'], e['next_offset'])
        drive_start = e.get('drive_start', e['t0'])
        f = float(np.clip((now-drive_start)/e['drive_dt'], 0, 1))
        # Geometry interpolation is ONLY between measured state endpoints.
        pos = self.screen(p0*(1-f)+p1*f)
        theta = math.atan2(*((p1-p0)*self.stretch)[::-1])
        completed = e['step'] if now >= e['t1'] else e['step']-1
        previous = events[idx-1] if idx else {}
        active = e if now >= e['t1'] else previous
        done = completed >= log.laps*self.track.n
        return {'pos': pos, 'angle': theta, 'lap': min(log.laps, completed//self.track.n+1),
                'crashes': active.get('cumulative_crashes', 0), 'reward': active.get('cumulative_reward', 0.),
                'done': done, 'speed': 0. if done or now < drive_start or f >= 1 else e['speed_mps'],
                'crashing': bool(e['crash'] and drive_start+e['drive_dt'] <= now < e['t1']),
                'step': completed, 'finish_time_s': e['t1'] if done else None}

    def plot(self, d, box, log, now, metric, title, limits=None):
        x0, y0, x1, y1 = box
        d.rounded_rectangle(box, 15, fill=CARD)
        label(d, (x0+18, y0+10), title, 36, TEXT, True)
        rows = [r for r in log.metrics if r['end_time_s'] <= now]
        values = [r[metric] for r in log.metrics]
        if limits is None:
            limits = (min(values+[0.]), max(values+[1.]))
        low, high = limits
        if high-low < 1:
            high = low+1
        left, right, top, bottom = x0+82, x1-24, y0+80, y1-40
        for frac in (0., .5, 1.):
            yy = bottom-(bottom-top)*frac
            d.line((left, yy, right, yy), fill='#2b3b4e')
            label(d, (left-7, yy), f'{low+(high-low)*frac:.0f}', 25, MUTED, anchor='rm')
        for lap in (1, max(1, log.laps//2), log.laps):
            xx = left+(right-left)*(lap-1)/max(log.laps-1, 1)
            label(d, (xx, bottom+19), str(lap), 26, MUTED, anchor='mm')
        for car in log.cars:
            pts = [(left+(right-left)*(r['lap']-1)/max(log.laps-1,1),
                    bottom-(bottom-top)*(r[metric]-low)/(high-low)) for r in rows if r['car']==car]
            if len(pts)>1:
                d.line(pts, fill=COLORS[car], width=4)
            for x,y in pts:
                d.ellipse((x-3,y-3,x+3,y+3), fill=COLORS[car])

    def panel(self, log, now, sharing=False, limits=None):
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        training = len(log.cars)==1
        title = 'Green / Learning the Track' if training else ('With Knowledge Sharing' if sharing else 'Without Knowledge Sharing')
        if training and log.label.startswith('Extra'):
            title = 'GREEN / EXTRA PRACTICE'
        label(d, (34, 12), title, 55, TEXT, True)
        subtitle = '(Independent Agent Learning)' if not sharing else '(Cooperative Multi-Agent Learning)'
        if training:
            subtitle = '(Practice and Policy Learning)'
        label(d, (35, 80), subtitle, 42, MUTED)
        for i, car in enumerate(log.cars):
            snap = self.snapshot(log, car, now)
            y = 139+i*51
            d.rounded_rectangle((30, y, 930, y+46), 10, fill=CARD)
            if snap['done']:
                elapsed = round(snap['finish_time_s'], 1)
                minutes, seconds = divmod(elapsed, 60)
                status = f'DONE {int(minutes):02d}:{seconds:04.1f}'
            else:
                status = f'LAP {snap["lap"]}/{log.laps}'
            role = 'Online Learning Agent'
            if car == 'green':
                role = (f'Agent Trained for {log.training_laps} Laps'
                        if log.training_laps is not None else 'Training Agent')
            label(d, (45, y), f'{car.title()} ({role})', 38, COLORS[car], True)
            label(d, (913, y+9), status, 28 if not snap['done'] else 24, TEXT, anchor='ra')
        snaps = {c: self.snapshot(log,c,now) for c in log.cars}
        if sharing:
            recent = [m for m in log.messages if 0 <= now-m['time_s'] < 2.0]
            for m in recent[-6:]:
                a, b = snaps[m['sender']]['pos'], snaps[m['recipient']]['pos']
                d.line([tuple(a),tuple(b)], fill='#678891', width=2)
        # Positions come from the traffic-aware event log, including waits.
        for car, snap in snaps.items():
            self.car(im, snap['pos'], snap['angle'], COLORS[car], car, snap['crashing'])
        d = ImageDraw.Draw(im)
        if sharing:
            delivered = self.delivered_transitions(log, now)
            d.rounded_rectangle((744,736,928,798),10,fill=CARD,outline='#375968',width=2)
            label(d,(752,741),'Shared transitions',19,TEXT,True)
            label(d,(752,765),f'{delivered:,} so far',24,COLORS['green'],True)
        limits = limits or {}
        self.plot(d,(22,822,468,1058),log,now,'reward','Reward',limits.get('reward'))
        self.plot(d,(488,822,938,1058),log,now,'lap_time_s','Lap Time',limits.get('lap_time_s'))
        return im

    @staticmethod
    def delivered_transitions(log, now):
        """Count actual per-recipient deliveries completed by the displayed time."""
        return sum(m['transitions'] for m in log.messages if m['time_s'] <= now)

    def comparison(self, left, right, now):
        limits = {}
        for metric in ('reward','lap_time_s'):
            values = [r[metric] for log in (left,right) for r in log.metrics]
            lo, hi = min(values+[0.]), max(values+[1.])
            limits[metric] = (lo, hi+max(1., (hi-lo)*.05))
        im = Image.new('RGB',(1920,1080),BG)
        im.paste(self.panel(left,now,False,limits),(0,0))
        im.paste(self.panel(right,now,True,limits),(960,0))
        ImageDraw.Draw(im).line((960,20,960,1060),fill='#3a5067',width=2)
        return im

    def training(self, log, now, report=None):
        im = Image.new('RGB',(1920,1080),BG)
        im.paste(self.panel(log,now), (0,0))
        d = ImageDraw.Draw(im)
        label(d,(1030,105),'CAN EXPERIENCE',48,TEXT,True)
        label(d,(1030,168),'BECOME KNOWLEDGE?',48,COLORS['green'],True)
        label(d,(1030,242),log.label,25,MUTED,True)
        first = 'Green continues from its last checkpoint.' if log.label.startswith('Extra') else 'Green starts with an untrained Q-table.'
        lines = [('01',first),
                 ('02','Steering and speed are chosen by its policy.'),
                 ('03','Reward penalizes time and boundary events.'),
                 ('04','Every update uses an observed transition.'),
                 ('05','Red and blue join in the next experiment.')]
        for i,(num,txt) in enumerate(lines):
            y = 310+i*90
            label(d,(1030,y),num,30,COLORS['green'],True)
            label(d,(1100,y+6),txt,22,TEXT)
        label(d,(1030,833),'Measured learning, not scripted improvement.',24,TEXT,True)
        label(d,(1030,880),'Practice builds a policy; evaluation checks it.',20,MUTED)
        if report:
            label(d,(1030,924),f'Expert preparation: {report["total_practice_laps"]} total practice laps',20,MUTED)
        label(d,(1030,991),'Educational simulation. Not a validated autonomous-driving system.',18,MUTED)
        return im


def live_view(track):
    """Notebook display handle updated while training, without clearing other cells."""
    from IPython.display import display
    renderer = Renderer(track)
    handle = display(Image.new('RGB',(960,540),BG), display_id=True)
    last = [0.]
    def callback(log, now):
        if time.monotonic()-last[0] < .20:
            return
        last[0] = time.monotonic()
        im = renderer.panel(log,now,'With knowledge' in log.label)
        handle.update(im.resize((640,720),Image.Resampling.LANCZOS))
    return callback


def writer(path, cfg):
    import imageio.v2 as imageio
    return imageio.get_writer(str(path), fps=cfg.fps, codec='libx264', quality=8,
                             pixelformat='yuv420p', macro_block_size=1,
                             output_params=['-movflags','+faststart','-preset','fast'])


def render_video(path, duration, frame_function, cfg, progress=None):
    """Stream frames to FFmpeg, never hold a complete movie in RAM."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    frames = int(math.ceil(duration/cfg.playback_speed*cfg.fps))+1
    with writer(path,cfg) as out:
        for i in range(frames):
            now = min(duration,i/cfg.fps*cfg.playback_speed)
            im = frame_function(now)
            if im.size != tuple(cfg.video_size):
                im = im.resize(tuple(cfg.video_size),Image.Resampling.LANCZOS)
            out.append_data(np.asarray(im))
            if progress and (i % max(cfg.fps*5,1)==0 or i==frames-1):
                progress(f'{path.name}: {i+1:,}/{frames:,} frames')
    return path


def combine_videos(left, right, output, fps=30):
    """Side-by-side independently encoded videos; pad the shorter with its last frame.

    Supply matching playback rates to preserve common simulated time. Generic helper;
    export_all uses direct telemetry rendering for matching chart scales.
    """
    import imageio.v2 as imageio
    readers = [imageio.get_reader(str(p)) for p in (left,right)]
    try:
        meta = [r.get_meta_data() for r in readers]
        if any(abs(float(m['fps'])-fps) > .1 for m in meta):
            raise ValueError('Both source videos must have the requested FPS.')
        iterators = [iter(r) for r in readers]
        current, ended = [None,None],[False,False]
        cfg = Config(fps=fps)
        with writer(output,cfg) as out:
            while True:
                got = False
                for i in range(2):
                    if not ended[i]:
                        try:
                            current[i] = next(iterators[i]); got = True
                        except StopIteration:
                            ended[i] = True
                if not got:
                    break
                if any(c is None for c in current):
                    raise ValueError('An input video has no readable frames.')
                h = min(current[0].shape[0], current[1].shape[0])
                panels = [np.asarray(Image.fromarray(c).resize((int(c.shape[1]*h/c.shape[0])//2*2,h//2*2))) for c in current]
                out.append_data(np.concatenate(panels,axis=1))
    finally:
        for r in readers:
            r.close()
    return Path(output)


def concatenate_videos(paths, output, fps=30):
    """Stream a sequential full movie; no shell commands or fragile quoted paths."""
    import imageio.v2 as imageio
    expected_shape = None
    with writer(output,Config(fps=fps)) as out:
        for path in paths:
            reader = imageio.get_reader(str(path))
            try:
                if abs(reader.get_meta_data()['fps']-fps) > .1:
                    raise ValueError('Video FPS does not match.')
                for frame in reader:
                    if expected_shape is None:
                        expected_shape = frame.shape
                    if frame.shape != expected_shape:
                        raise ValueError('All clips must have identical frame dimensions.')
                    out.append_data(frame)
            finally:
                reader.close()
    return Path(output)


def export_all(track,cfg,initial,extra_logs,report,results,out_dir,progress=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    renderer = Renderer(track)
    clips = []
    logs = [initial]+extra_logs
    for i,log in enumerate(logs):
        name = '01_green_training.mp4' if i==0 else f'01_extra_practice_{i:02d}.mp4'
        path = render_video(out_dir/name,log.duration,
                            lambda t,log=log: renderer.training(log,t,report),cfg,progress)
        clips.append(path)
    left,right = results['no_sharing'],results['sharing']
    duration = max(left.duration,right.duration)
    limits = {}
    for metric in ('reward','lap_time_s'):
        vals = [r[metric] for log in (left,right) for r in log.metrics]
        limits[metric] = (min(vals+[0.]),max(vals+[1.])*1.05 if metric=='lap_time_s' else 1.)
    # Both standalone clips cover the same simulation clock, including finish holds.
    half_cfg = Config(**{**asdict(cfg),'video_size':(cfg.video_size[0]//2//2*2,cfg.video_size[1])})
    for log,key,sharing in ((left,'02_no_sharing',False),(right,'03_with_sharing',True)):
        render_video(out_dir/f'{key}.mp4',duration,
                     lambda t,log=log,sharing=sharing:renderer.panel(log,t,sharing,limits),half_cfg,progress)
    side = render_video(out_dir/'04_side_by_side.mp4',duration,
                        lambda t:renderer.comparison(left,right,t),cfg,progress)
    renderer.comparison(left,right,duration).save(out_dir/'comparison_final.png')
    return {'comparison':side,'green_training':clips[0]}


def save_plots(results, out_dir):
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    fig,axs = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for row,(key,log) in enumerate(results.items()):
        for col,(metric,title) in enumerate([('reward','Training return (higher is better)'),
                                            ('lap_time_s','Training lap time (s)'),('crashes','Boundary events')]):
            ax = axs[row,col]
            for car in log.cars:
                r = log.rows(car)
                ax.plot([x['lap'] for x in r],[x[metric] for x in r],'-o',color=COLORS[car],label=car,ms=4)
            ax.set(title=f'{key.replace("_"," ").title()}\n{title}',xlabel='Completed lap')
            ax.grid(alpha=.2); ax.legend()
    # Identical limits for each matched pair.
    for col in range(3):
        lo = min(axs[row,col].get_ylim()[0] for row in range(2))
        hi = max(axs[row,col].get_ylim()[1] for row in range(2))
        for row in range(2):
            axs[row,col].set_ylim(lo,hi)
    fig.savefig(out_dir/'learning_curves.png',dpi=180)
    plt.close(fig)
    fig,axs = plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for key,log in results.items():
        for car in ('red','blue'):
            rows = [r for r in log.evaluations if r['car']==car]
            for ax,metric in zip(axs,('lap_time_s','crashes')):
                ax.plot([r['after_lap'] for r in rows],[r[metric] for r in rows],
                        '-' if key=='sharing' else '--',color=COLORS[car],label=f'{car}: {key}')
    for ax,title in zip(axs,('Greedy evaluation lap time (s)','Greedy evaluation boundary events')):
        ax.set(title=title,xlabel='Training laps completed'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(out_dir/'greedy_evaluation.png',dpi=180)
    plt.close(fig)


def repeated_seeds(cfg, seeds, out_dir):
    """Optional full paired trials, no videos and no seed selection."""
    out_dir = Path(out_dir)
    rows=[]
    for seed in seeds:
        local=Config(**{**asdict(cfg),'seed':int(seed)})
        track=Track(local.segments)
        folder=out_dir/f'seed_{seed}'
        expert,_,_,report=train_expert(track,local,folder)
        results,_=compare(track,local,expert,folder)
        for row in summary_rows(results):
            rows.append({'seed':seed,'expert_ready':report['ready'],**row})
    write_csv(out_dir/'all_seeds_summary.csv',rows)
    return rows


def environment_report(cfg, path):
    import importlib.metadata
    packages={}
    for name in ('numpy','Pillow','matplotlib','imageio','imageio-ffmpeg','jupyterlab'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]='not installed'
    report={'python':platform.python_version(),'platform':platform.platform(),
            'packages':packages,'config':asdict(cfg)}
    Path(path).write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
