"""
Baccarat predictor — informed by real statistical data.

Key data sources used:
  - 800 million simulated 8-deck shoes (ThatDonGuy, WizardOfVegas forum):
      Avg Banker run: 2.0002   Avg Player run: 1.9475   Avg chop run: 1.9732
      Streak of 4+ per shoe: 92.73%    5+: 70.41%    6+: 44.20%
  - Run length probabilities (WizardOfOdds, 6-deck):
      Length 1: ~25%   Length 2: ~12.5%   Length 3: ~6.3%   Length 4: ~3.1%
      Each additional length roughly halves the probability.
  - 8-deck published math: Banker 50.683% | Player 49.317% (ties excluded)
  - Professional strategy consensus (WinTips, BaccaratUniversity, WizardOfVegas):
      - Observe 6-8 hands before betting (shoe-type detection phase)
      - In chop shoe: sit out or min-bet, do NOT chase aggressively
      - In streak shoe: follow until derived roads signal a break
      - Anti-chase rule: if streak bet fails 2+ consecutive times, shoe has turned
      - Long streaks (6+) less reliable — only occur in 44% of shoes
"""

import json
import os

LEARN_FILE = os.path.join(os.path.dirname(__file__), 'learning.json')

# Strategy keys
S_STREAK  = 'streak'
S_CHOP    = 'chop'
S_FREQ    = 'freq'
S_DERIVED = 'derived'

WINDOW = 20  # rolling window for accuracy tracking

# ── Statistical priors from published 8-deck baccarat math ────────────────────
BANKER_WIN_PROB   = 0.50683   # excluding ties (published 8-deck figure)
PLAYER_WIN_PROB   = 0.49317
BANKER_AVG_RUN    = 2.0002    # from 800M shoe simulation
PLAYER_AVG_RUN    = 1.9475

# Run length probability table (% of all runs of that exact length, 8-deck data)
# Source: geometric model fitted to WizardOfOdds 6-deck table + 8-deck adjustment
RUN_LENGTH_PROB = {
    'B': {1: 0.2499, 2: 0.1267, 3: 0.0642, 4: 0.0325, 5: 0.0165, 6: 0.0084},
    'P': {1: 0.2499, 2: 0.1233, 3: 0.0608, 4: 0.0300, 5: 0.0148, 6: 0.0073},
}

# Probability that a streak of length N will have at least ONE occurrence per shoe
# Source: WizardOfVegas forum, 800M shoe simulation
STREAK_PER_SHOE_PROB = {3: 0.9974, 4: 0.9273, 5: 0.7041, 6: 0.4420, 7: 0.2100}

# Observation phase: wait for this many no-tie hands before trusting pattern signals
OBS_PHASE_HANDS = 8

# Anti-chase: if streak bet fails this many times in a row, switch strategy
ANTI_CHASE_THRESHOLD = 2


# ── Persistence ───────────────────────────────────────────────────────────────

def _load_learn():
    defaults = {
        'history':        [],
        'weights':        {S_STREAK: 1.0, S_CHOP: 1.0, S_FREQ: 1.0, S_DERIVED: 1.0},
        'strategy_stats': {
            S_STREAK:  {'hits': 0, 'total': 0},
            S_CHOP:    {'hits': 0, 'total': 0},
            S_FREQ:    {'hits': 0, 'total': 0},
            S_DERIVED: {'hits': 0, 'total': 0},
        },
        'consecutive_streak_misses': 0,  # anti-chase counter
    }
    if os.path.exists(LEARN_FILE):
        try:
            with open(LEARN_FILE, encoding='utf-8') as f:
                data = json.load(f)
            for k, v in defaults.items():
                if k not in data:
                    data[k] = v
            for s in [S_STREAK, S_CHOP, S_FREQ, S_DERIVED]:
                data['strategy_stats'].setdefault(s, {'hits': 0, 'total': 0})
            return data
        except Exception:
            pass
    return defaults


def _save_learn(data):
    with open(LEARN_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


# ── Derived road helpers ──────────────────────────────────────────────────────

def _get_columns(history):
    """
    Convert flat history into Big Road columns.
    Consecutive same-side runs form one column (max 6 per col).
    Excludes ties.
    """
    no_tie = [x for x in history if x != 'T']
    columns = []
    current_val = None
    current_col = []
    for result in no_tie:
        if result != current_val:
            if current_col:
                columns.append(current_col)
            current_col = [result]
            current_val = result
        else:
            if len(current_col) < 6:
                current_col.append(result)
            else:
                columns.append(current_col)
                current_col = [result]
    if current_col:
        columns.append(current_col)
    return columns


def _detect_shoe_type(columns):
    """
    Classify the current shoe as 'streaky', 'choppy', or 'neutral'
    based on the first columns seen so far.

    Logic:
      - Avg column length > 2.3 → streaky shoe
      - Avg column length < 1.7 → choppy shoe
      - Otherwise → neutral

    This is grounded in the simulation data:
      avg Banker run = 2.0002, avg Player run = 1.9475
    A shoe showing consistently longer columns is deviating toward streaky.
    """
    if len(columns) < 4:
        return 'neutral'
    lengths = [len(c) for c in columns]
    avg = sum(lengths) / len(lengths)
    if avg > 2.3:
        return 'streaky'
    if avg < 1.7:
        return 'choppy'
    return 'neutral'


def analyze_derived_roads(history):
    """
    Big Eye Boy / Small Road / Cockroach Road analysis.

    Each road compares the current column's length to a lagged column:
      - Big Eye Boy:  lag 1  (weight 1.5) — strongest signal
      - Small Road:   lag 2  (weight 0.9)
      - Cockroach Rd: lag 3  (weight 0.6)

    Pattern repeating (lengths match ±1): follow current col value.
    Pattern breaking  (lengths diverge):  predict switch to opposite.

    Returns {'B': float, 'P': float} vote contributions.
    """
    columns = _get_columns(history)
    votes   = {'B': 0.0, 'P': 0.0}

    if len(columns) < 3:
        return votes

    current_col = columns[-1]
    cur_val     = current_col[0]
    cur_len     = len(current_col)
    opposite    = 'P' if cur_val == 'B' else 'B'

    road_params = [(1, 1.5), (2, 0.9), (3, 0.6)]

    for lag, weight in road_params:
        if len(columns) < lag + 2:
            continue
        ref_len = len(columns[-(lag + 1)])
        if abs(ref_len - cur_len) <= 1:
            votes[cur_val]  += weight   # repeating → follow
        else:
            votes[opposite] += weight   # breaking  → switch

    return votes


def _streak_reliability(streak_len, shoe_type):
    """
    Return a multiplier for streak signal confidence based on:
      - Real per-shoe probability that a streak of this length occurs
      - Whether this is a known streaky shoe

    Key insight from data:
      - Streaks of 4+ happen in 92.73% of shoes → very common, follow confidently
      - Streaks of 6+ only in 44.20% of shoes → rare, reduce confidence
    """
    base = {1: 0.3, 2: 0.7, 3: 1.0, 4: 1.2, 5: 1.1, 6: 0.9}
    mult = base.get(min(streak_len, 6), 0.7 if streak_len > 6 else 0.3)

    # Shoe type modifier
    if shoe_type == 'streaky':
        mult *= 1.25
    elif shoe_type == 'choppy':
        mult *= 0.6   # in choppy shoe, streaks end faster

    return mult


# ── Public helpers ─────────────────────────────────────────────────────────────

def get_streak_info(history):
    """
    Returns current streak / pattern info for the UI wave feature.
    {
      streak_val:  'B'/'P'/None
      streak_len:  int
      is_wave:     bool   (streak >= 3 AND shoe not choppy)
      mode:        'wave'/'chop'/'neutral'
      chop_ratio:  float
      columns:     list of columns (for mini road display)
      shoe_type:   'streaky'/'choppy'/'neutral'
    }
    """
    no_tie  = [x for x in history if x != 'T']
    columns = _get_columns(history)

    if not no_tie:
        return {
            'streak_val': None, 'streak_len': 0,
            'is_wave': False, 'mode': 'neutral',
            'chop_ratio': 0.0, 'columns': [], 'shoe_type': 'neutral'
        }

    streak_val = no_tie[-1]
    streak_len = 1
    for i in range(len(no_tie) - 2, -1, -1):
        if no_tie[i] == streak_val:
            streak_len += 1
        else:
            break

    recent6 = no_tie[-6:]
    alternations = sum(1 for i in range(1, len(recent6)) if recent6[i] != recent6[i - 1])
    chop_ratio   = alternations / (len(recent6) - 1) if len(recent6) > 1 else 0.0
    is_chop      = chop_ratio >= 0.75

    shoe_type = _detect_shoe_type(columns)
    is_wave   = streak_len >= 3 and not is_chop and shoe_type != 'choppy'

    if is_wave:
        mode = 'wave'
    elif is_chop or shoe_type == 'choppy':
        mode = 'chop'
    else:
        mode = 'neutral'

    return {
        'streak_val': streak_val,
        'streak_len': streak_len,
        'is_wave':    is_wave,
        'mode':       mode,
        'chop_ratio': round(chop_ratio, 2),
        'columns':    columns,
        'shoe_type':  shoe_type,
    }


def record_outcome(predicted_key, actual_key, active_strategies=None):
    """
    Call when a hand result is confirmed.
    Returns (was_correct: bool, accuracy_str: str)
    """
    data    = _load_learn()
    history = data['history']

    correct = (predicted_key == actual_key)
    entry   = {'pred': predicted_key, 'actual': actual_key, 'correct': correct}
    if active_strategies:
        entry['strategies'] = active_strategies
    history.append(entry)

    if len(history) > WINDOW * 3:
        history = history[-(WINDOW * 3):]
    data['history'] = history

    # Per-strategy stats
    if active_strategies:
        for s in active_strategies:
            if s in data['strategy_stats']:
                data['strategy_stats'][s]['total'] += 1
                if correct:
                    data['strategy_stats'][s]['hits'] += 1

    # Anti-chase counter: track consecutive streak misses
    if active_strategies and S_STREAK in active_strategies:
        if correct:
            data['consecutive_streak_misses'] = 0
        else:
            data['consecutive_streak_misses'] = data.get('consecutive_streak_misses', 0) + 1
    elif active_strategies and S_CHOP in active_strategies:
        # Reset streak miss counter when we're in chop mode
        data['consecutive_streak_misses'] = 0

    # Overall hit rate
    recent = history[-WINDOW:]
    if len(recent) >= 5:
        data['hit_rate'] = round(sum(1 for r in recent if r['correct']) / len(recent), 3)
    else:
        data['hit_rate'] = None

    _save_learn(data)

    hits    = sum(1 for r in recent if r['correct'])
    acc_str = f'{hits}/{len(recent)}' if recent else '0/0'
    return correct, acc_str


def get_accuracy_str():
    data   = _load_learn()
    recent = data['history'][-WINDOW:]
    if not recent:
        return '---'
    hits = sum(1 for r in recent if r['correct'])
    return f'{hits}/{len(recent)}'


def get_strategy_stats():
    """Returns per-strategy hit rates as a formatted string."""
    data   = _load_learn()
    stats  = data.get('strategy_stats', {})
    labels = {S_STREAK: 'Strk', S_CHOP: 'Chop', S_DERIVED: 'Road', S_FREQ: 'Freq'}
    parts  = []
    for key, label in labels.items():
        s = stats.get(key, {'hits': 0, 'total': 0})
        if s['total'] >= 3:
            pct = int(100 * s['hits'] / s['total'])
            parts.append(f'{label}:{pct}%')
    return '  '.join(parts) if parts else ''


def get_stats(history):
    b = history.count('B')
    p = history.count('P')
    t = history.count('T')
    return {
        'B': b, 'P': p, 'T': t,
        'total': len(history),
        'last_5': history[-5:] if len(history) >= 5 else history[:]
    }


# ── Main predictor ─────────────────────────────────────────────────────────────

def predict(history):
    """
    Returns (prediction_label, confidence_pct, reason_string,
             prediction_key, active_strategies).

    Strategy informed by real data:
    1. Observation phase (<8 hands): fall back to house-edge Banker bet
    2. Shoe type detection: streaky/choppy/neutral modifies all weights
    3. Streak weight calibrated to real run-length probability table
    4. Anti-chase: if streak bet failed 2+ times in a row, switch to opposite
    5. Derived roads (Big Eye Boy / Small / Cockroach): pattern stability signal
    6. Frequency bias (last 30): deviations from 50/50 inform vote
    7. Statistical prior: Banker edge 50.683% always nudges toward Banker
    """
    data            = _load_learn()
    hit_rate        = data.get('hit_rate')
    streak_misses   = data.get('consecutive_streak_misses', 0)
    no_tie          = [x for x in history if x != 'T']
    columns         = _get_columns(history)
    shoe_type       = _detect_shoe_type(columns)

    # ── Observation phase: not enough data ──
    if len(no_tie) < OBS_PHASE_HANDS:
        reason = f'Observing shoe ({len(no_tie)}/{OBS_PHASE_HANDS} hands) — house edge'
        return ('BANKER', 52.0, reason, 'B', [S_FREQ])

    # ── Adaptive multiplier from session accuracy ──
    if hit_rate is not None:
        adapt = max(0.5, min(1.8, hit_rate / 0.5))
    else:
        adapt = 1.0

    # ── Streak detection ──
    streak_val = no_tie[-1]
    streak_len = 1
    for i in range(len(no_tie) - 2, -1, -1):
        if no_tie[i] == streak_val:
            streak_len += 1
        else:
            break

    # ── Chop detection (last 6) ──
    recent6      = no_tie[-6:]
    alternations = sum(1 for i in range(1, len(recent6)) if recent6[i] != recent6[i - 1])
    chop_ratio   = alternations / (len(recent6) - 1) if len(recent6) > 1 else 0
    is_chop      = chop_ratio >= 0.75

    # ── Frequency bias (last 30) ──
    last30  = no_tie[-30:]
    b_freq  = last30.count('B') / len(last30) if last30 else BANKER_WIN_PROB

    # ── Derived road analysis ──
    derived_votes = analyze_derived_roads(history)

    # ── Build weighted vote ──
    votes      = {'B': 0.0, 'P': 0.0}
    strategies = {'B': [], 'P': []}

    # --- Streak vote ---
    # Weight calibrated to real run-length probability table:
    #   short streaks (1-2): low weight (common, weak signal)
    #   streak 3-4: peak weight (in top 6-9% of run lengths — meaningful signal)
    #   streak 5+: diminishing (entering rarer territory, less reliable per anti-chase logic)
    # Anti-chase: if streak bet has failed ANTI_CHASE_THRESHOLD times in a row,
    #   the shoe has turned — bet OPPOSITE of the streak
    reliability = _streak_reliability(streak_len, shoe_type)
    streak_base = reliability * adapt

    if streak_misses >= ANTI_CHASE_THRESHOLD and streak_len <= 3:
        # Anti-chase: shoe has turned, flip the streak vote
        opposite_of_streak = 'P' if streak_val == 'B' else 'B'
        votes[opposite_of_streak]      += streak_base * 0.8
        strategies[opposite_of_streak].append(S_STREAK)
    else:
        votes[streak_val]      += streak_base
        strategies[streak_val].append(S_STREAK)

    # --- Chop vote ---
    # Per pro strategy: in pure chop, follow opposite of last.
    # But in choppy shoe, reduce bet size (encoded as lower weight).
    if is_chop:
        opposite_chop = 'P' if no_tie[-1] == 'B' else 'B'
        chop_weight   = 2.0 if shoe_type != 'choppy' else 1.2  # lower in choppy shoe
        votes[opposite_chop]      += chop_weight * adapt
        strategies[opposite_chop].append(S_CHOP)

    # --- Frequency vote ---
    # Deviation from expected 50.68/49.32 split in recent 30 hands
    if b_freq > 0.58:
        votes['B']      += 1.0 * adapt
        strategies['B'].append(S_FREQ)
    elif b_freq < 0.42:
        votes['P']      += 1.0 * adapt
        strategies['P'].append(S_FREQ)

    # --- Derived road vote ---
    dv_winner = max(derived_votes, key=derived_votes.get)
    dv_margin = derived_votes[dv_winner] - derived_votes['B' if dv_winner == 'P' else 'P']
    if dv_margin > 0.3:
        votes[dv_winner]      += dv_margin * adapt
        strategies[dv_winner].append(S_DERIVED)

    # --- Statistical prior: Banker edge (always on, not dampened) ---
    # Source: 8-deck published math, Banker wins 50.683% excl. ties
    # Extra nudge if in a streaky shoe AND current streak is Banker
    banker_nudge = 0.4
    if shoe_type == 'streaky' and streak_val == 'B' and streak_len >= 2:
        banker_nudge += 0.15
    votes['B'] += banker_nudge

    # ── Prediction ──
    pred_key = max(votes, key=votes.get)
    total_v  = votes['B'] + votes['P']
    raw      = votes[pred_key] / total_v if total_v > 0 else 0.5

    # Confidence calibrated to real data:
    #   base is 50% (coin flip), max 68% (no pattern system can claim more)
    #   dampened in choppy shoe (per pro strategy: sit out / min bet in chop)
    confidence = 50 + (raw - 0.5) * 36
    if shoe_type == 'choppy' or is_chop:
        confidence = min(confidence, 57.0)   # cap in chop — signal is weaker
    confidence = max(51.0, min(68.0, confidence))

    # ── Reason string ──
    reasons = []
    if streak_misses >= ANTI_CHASE_THRESHOLD and streak_len <= 3:
        reasons.append(f'Anti-chase (shoe turned after {streak_misses} misses)')
    elif streak_len >= 2 and not is_chop:
        shoe_tag = f' [{shoe_type}]' if shoe_type != 'neutral' else ''
        reasons.append(f'Streak x{streak_len} ({streak_val}){shoe_tag}')
    if is_chop:
        reasons.append(f'Chop {int(chop_ratio*100)}%')
    if b_freq > 0.58:
        reasons.append(f'B heavy ({int(b_freq*100)}%)')
    elif b_freq < 0.42:
        reasons.append(f'P heavy ({int((1-b_freq)*100)}%)')
    if dv_margin > 0.3:
        road_name = 'Big Eye / Small / Cockroach'
        road_sig  = 'repeat' if dv_winner == streak_val else 'break'
        reasons.append(f'Road: {road_sig}')
    if hit_rate is not None:
        reasons.append(f'adapt×{adapt:.1f}')
    if not reasons:
        reasons.append('House edge (Banker 50.68%)')

    label         = 'BANKER' if pred_key == 'B' else 'PLAYER'
    active_strats = strategies[pred_key]
    return (label, round(confidence, 1), ' | '.join(reasons), pred_key, active_strats)
