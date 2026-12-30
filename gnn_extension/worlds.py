"""Generate labelled synthetic pools with the repository's own simulator (kit.py).

The ten shipped pools hold 84 mutual acceptances in total, too few to train and test
a neural network, so extra pools are drawn from declared seeds.

Each world is played for 60 days by the kit's baseline policy. A snapshot is taken at
day CUTOFF from `Simulator.observe()`, so it holds only what a policy could see that
day. Introductions made from that day on are the prediction targets.

`truth` holds the simulator's hidden probabilities. It is used ONLY to score matchings,
never as a model input.
"""
import copy
import gzip
import itertools
import json
import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kit import HARD, Simulator, baseline_asks, baseline_match, eligibility, generate  # noqa: E402

CUTOFF, HORIZON = 30, 60
SPLIT_SEEDS = {'train': range(710000, 710120), 'val': range(720000, 720030), 'test': range(730000, 730060)}
CACHE = Path(__file__).resolve().parent / 'cache'
# 7-point Gauss-Hermite rule for a standard normal (probabilists' nodes).
GH = [(0.0, 0.457142857142857), (1.154405394739968, 0.240123178605013), (-1.154405394739968, 0.240123178605013),
      (2.366759410734541, 0.030757123967586), (-2.366759410734541, 0.030757123967586),
      (3.750439717725742, 0.000548268855972), (-3.750439717725742, 0.000548268855972)]


def recorded_mutual_yes(events, introduction_id):
    values = [e['value'] for e in events
              if e['introduction_id'] == introduction_id and e['event'] == 'introduction_response']
    return int(values == ['yes', 'yes'])


def true_probability(sim, i, j):
    """P(both answer and both say yes): the event the models predict. Hidden from them."""
    a, b = sim.members[i], sim.members[j]
    p = sum(w * sim._prob(a, b, .45 * x) * sim._prob(b, a, .45 * x) for x, w in GH)
    return p * a['response_rate'] * b['response_rate']


def make_world(seed):
    sim = Simulator(generate(seed, 200, f'gnn_{seed}'))
    snapshot = None
    for day in range(HORIZON):
        if day == CUTOFF:
            snapshot = sim.observe()
            snapshot_past = set(sim.past)
            truth_at_cutoff = copy.copy(sim)
        sim.resolve_asks(baseline_asks(sim.observe()))
        sim.advance(baseline_match(sim.observe()))
    targets = [[i['user_a'], i['user_b'], recorded_mutual_yes(sim.events, i['introduction_id'])]
               for i in sim.introductions if i['assigned_day'] >= CUTOFF]

    def candidate_pairs(members):
        return [[a['member_id'], b['member_id'],
                 true_probability(truth_at_cutoff, a['member_id'], b['member_id'])]
                for a, b in itertools.combinations(members, 2)
                if tuple(sorted((a['member_id'], b['member_id']))) not in snapshot_past
                and eligibility(a, b)['status'] == 'feasible']

    free = [m for m in snapshot['members'] if m['available']]
    return {'seed': seed, 'state': snapshot, 'targets': targets,
            'candidates': {'day30': candidate_pairs(free)}}


def full_market(world):
    """A crowded what-if market from the same snapshot: every person who has arrived counts as free, and
    has answered every hard constraint they would disclose. Past pairs stay excluded. On day 30 itself
    only a few people are free, so that real snapshot barely tests a matching method."""
    sim = Simulator(generate(world['seed'], 200, f"gnn_{world['seed']}"))
    members = copy.deepcopy(world['state']['members'])
    for m in members:
        for k in HARD:
            if m['field_status'][k] != 'declined':
                m['fields'][k] = copy.deepcopy(sim.members[m['member_id']]['truth'][k])
    past = {tuple(sorted((i['user_a'], i['user_b']))) for i in world['state']['introductions']}
    return [[a['member_id'], b['member_id'], true_probability(sim, a['member_id'], b['member_id'])]
            for a, b in itertools.combinations(members, 2)
            if tuple(sorted((a['member_id'], b['member_id']))) not in past and eligibility(a, b)['status'] == 'feasible']


def load_split(split, processes=None):
    path = CACHE / f'{split}.json.gz'
    if not path.exists():
        with multiprocessing.Pool(processes) as pool:
            worlds = pool.map(make_world, SPLIT_SEEDS[split])
        CACHE.mkdir(exist_ok=True)
        with gzip.open(path, 'wt') as f:
            json.dump(worlds, f)
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def public_world(pool_id, cutoff=15):
    """A shipped pool cut at `cutoff`. Targets are later introductions whose response deadline has passed."""
    folder = ROOT / 'data' / pool_id
    read = lambda name: [json.loads(line) for line in (folder / name).read_text().splitlines()]
    members, introductions, feedback = read('members.jsonl'), read('introductions.jsonl'), read('feedback.jsonl')
    members = [m for m in members if m['arrived_day'] <= cutoff]
    for m in members:
        for k, day in m['field_observed_day'].items():
            if day is not None and day > cutoff:
                m['fields'][k] = None
    known = {m['member_id'] for m in members}
    state = {'day': cutoff, 'members': members,
             'introductions': [i for i in introductions if i['assigned_day'] < cutoff],
             'feedback': [e for e in feedback if e['observed_day'] <= cutoff]}
    targets = [[i['user_a'], i['user_b'], recorded_mutual_yes(feedback, i['introduction_id'])]
               for i in introductions if i['assigned_day'] >= cutoff and i['response_deadline_day'] <= 30
               and {i['user_a'], i['user_b']} <= known]
    return {'seed': pool_id, 'state': state, 'targets': targets, 'candidates': {}}


if __name__ == '__main__':
    for name in SPLIT_SEEDS:
        worlds = load_split(name)
        y = [t[2] for w in worlds for t in w['targets']]
        print(name, 'pools', len(worlds), 'targets', len(y), 'mutual yes', sum(y))
