import json
import os

LEARN_FILE = os.path.join(os.path.dirname(__file__), 'learning.json')

# Strategy keys
S_STREAK = 'streak'
S_CHOP   = 'chop'
S_FREQ   = 'freq'

WINDOW = 20   # rolling window for accuracy tracking


def _load_learn():
    defaults = {
        'history':   [],   # list of {'pred': 'B'/'P', 'actual': 'B'/'P', 'strategies': [...]}
        'weights':   {S_STREAK: 1.0, S_CHOP: 1.0, S_FREQ: 1.0}
    }
    if os.path.exists(LEARN_FILE):
        try:
            with open(LEARN_FILE, encoding='utf-8') as f:
                data = json.load(f)
                # Merge in any missing keys
                for k, v in defaults.items():
                    if k not in data:
                        data[k] = v
                return data
        except Exception:
            pass
    return defaults


def _save_learn(data):
    with open(LEARN_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def record_outcome(predicted_key, actual_key):
    """
    Call this when a new bead plate result appears.
    predicted_key: 'B' or 'P'
    actual_key:    'B' or 'P'
    Updates rolling accuracy and adjusts strategy weights.
    Returns (was_correct: bool, accuracy_str: str)
    """
    data = _load_learn()
    history = data['history']

    # Find the last unresolved prediction entry and resolve it
    correct = (predicted_key == actual_key)
    history.append({'pred': predicted_key, 'actual': actual_key, 'correct': correct})

    # Keep only last WINDOW * 3 entries to prevent unbounded growth
    if len(history) > WINDOW * 3:
        history = history[-(WINDOW * 3):]
    data['history'] = history

    # Recalculate weights from last WINDOW outcomes
    recent = history[-WINDOW:]
    if len(recent) >= 5:
        hit_rate = sum(1 for r in recent if r['correct']) / len(recent)
        # If we are doing better than chance, boost; if worse, stay neutral
        # Simple approach: scale all weights by recent hit rate vs 0.5 baseline
        multiplier = max(0.5, min(2.0, hit_rate / 0.5))
        # Keep weights at 1.0 baseline; actual boost/penalty applied in predict()
        data['hit_rate'] = round(hit_rate, 3)
    else:
        data['hit_rate'] = None

    _save_learn(data)

    total = len(recent)
    hits  = sum(1 for r in recent if r['correct'])
    acc_str = f'{hits}/{total}' if total > 0 else '0/0'
    return correct, acc_str


def get_accuracy_str():
    """Returns 'hits/total' from the rolling window, or '---' if no data."""
    data = _load_learn()
    recent = data['history'][-WINDOW:]
    if not recent:
        return '---'
    hits = sum(1 for r in recent if r['correct'])
    return f'{hits}/{len(recent)}'


def get_stats(history):
    b = history.count('B')
    p = history.count('P')
    t = history.count('T')
    return {
        'B': b, 'P': p, 'T': t,
        'total': len(history),
        'last_5': history[-5:] if len(history) >= 5 else history[:]
    }


def predict(history):
    """
    Returns (prediction_label, confidence_pct, reason_string, prediction_key).
    prediction_label: 'BANKER' or 'PLAYER'
    prediction_key:   'B' or 'P'
    confidence_pct:   float 51-70
    reason_string:    short explanation
    """
    data    = _load_learn()
    hit_rate = data.get('hit_rate')

    # Adaptive weight multiplier: if recent accuracy > 50% we trust our signals
    # more; if < 50% we dampen them and lean harder on house edge
    if hit_rate is not None:
        adapt = max(0.5, min(1.8, hit_rate / 0.5))
    else:
        adapt = 1.0

    no_tie = [x for x in history if x != 'T']

    if len(no_tie) < 3:
        return ('BANKER', 52.0, 'Insufficient data (house edge)', 'B')

    # --- Streak detection ---
    streak_val = no_tie[-1]
    streak_len = 1
    for i in range(len(no_tie) - 2, -1, -1):
        if no_tie[i] == streak_val:
            streak_len += 1
        else:
            break

    # --- Chop detection (last 6) ---
    recent6 = no_tie[-6:]
    alternations = sum(1 for i in range(1, len(recent6)) if recent6[i] != recent6[i - 1])
    chop_ratio = alternations / (len(recent6) - 1) if len(recent6) > 1 else 0
    is_chop = chop_ratio >= 0.75

    # --- Frequency bias (last 30) ---
    last30 = no_tie[-30:]
    b_count = last30.count('B')
    b_freq  = b_count / len(last30) if last30 else 0.5

    # --- Weighted vote (with adaptive multiplier) ---
    votes = {'B': 0.0, 'P': 0.0}

    # Streak vote
    streak_base = (3.0 if streak_len >= 4
                   else 2.0 if streak_len == 3
                   else 1.0 if streak_len == 2
                   else 0.5)
    votes[streak_val] += streak_base * adapt

    # Chop vote
    if is_chop:
        opposite = 'P' if no_tie[-1] == 'B' else 'B'
        votes[opposite] += 2.5 * adapt

    # Frequency vote
    if b_freq > 0.60:
        votes['B'] += 1.0 * adapt
    elif b_freq < 0.40:
        votes['P'] += 1.0 * adapt

    # House edge nudge (always on, not dampened by adapt)
    votes['B'] += 0.3

    # --- Prediction and confidence ---
    pred_key = max(votes, key=votes.get)
    total_v  = votes['B'] + votes['P']
    raw      = votes[pred_key] / total_v if total_v > 0 else 0.5

    confidence = 50 + (raw - 0.5) * 40
    confidence = max(51.0, min(70.0, confidence))

    # --- Reason string ---
    reasons = []
    if streak_len >= 2 and not is_chop:
        reasons.append(f'Streak x{streak_len} ({streak_val})')
    if is_chop:
        reasons.append('Chop pattern')
    if b_freq > 0.60:
        reasons.append(f'B dominant ({int(b_freq*100)}%)')
    elif b_freq < 0.40:
        reasons.append(f'P dominant ({int((1-b_freq)*100)}%)')
    if hit_rate is not None:
        reasons.append(f'adapt x{adapt:.1f}')
    if not reasons:
        reasons.append('House edge (Banker)')

    label = 'BANKER' if pred_key == 'B' else 'PLAYER'
    return (label, round(confidence, 1), ' | '.join(reasons), pred_key)
