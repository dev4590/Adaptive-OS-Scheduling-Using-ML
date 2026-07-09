from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import os
import sys

app = Flask(__name__)
CORS(app)

# ── Load models ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path  = os.path.join(BASE_DIR, 'models', 'RandomForest.pkl')
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler.pkl')
le_path     = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')

model, scaler, le = None, None, None
model_error = None

try:
    with open(model_path,  'rb') as f: model  = pickle.load(f)
    with open(scaler_path, 'rb') as f: scaler = pickle.load(f)
    with open(le_path,     'rb') as f: le     = pickle.load(f)
except Exception as e:
    model_error = str(e)
    print(f"[WARN] Could not load models: {e}. Demo mode enabled.", file=sys.stderr)

# ── Scheduling helpers (copied from working_model.py) ─────────────────────────

def generate_processes_by_scenario(n_processes, scenario_type):
    if scenario_type == 0:
        arrival_times = np.sort(np.random.uniform(0, 10, n_processes))
        burst_times   = np.random.uniform(8, 12, n_processes)
        priorities    = np.random.randint(1, 10, n_processes)
    elif scenario_type == 1:
        arrival_times = np.sort(np.random.uniform(0, 5, n_processes))
        short_count   = n_processes // 2
        short_bursts  = np.random.uniform(1, 5, short_count)
        long_bursts   = np.random.uniform(15, 30, n_processes - short_count)
        burst_times   = np.concatenate([short_bursts, long_bursts])
        np.random.shuffle(burst_times)
        priorities    = np.random.randint(1, 10, n_processes)
    elif scenario_type == 2:
        arrival_times      = np.sort(np.random.uniform(0, 3, n_processes))
        high_priority_count = max(1, n_processes // 3)
        high_priorities    = np.random.randint(1, 3, high_priority_count)
        low_priorities     = np.random.randint(8, 11, n_processes - high_priority_count)
        priorities         = np.concatenate([high_priorities, low_priorities])
        massive_bursts     = np.random.uniform(25, 40, high_priority_count)
        tiny_bursts        = np.random.uniform(1, 4, n_processes - high_priority_count)
        burst_times        = np.concatenate([massive_bursts, tiny_bursts])
        indices = np.arange(n_processes)
        np.random.shuffle(indices)
        priorities  = priorities[indices]
        burst_times = burst_times[indices]
    elif scenario_type == 3:
        arrival_times = np.zeros(n_processes)
        burst_times   = np.full(n_processes, 20.0)
        priorities    = np.full(n_processes, 10)
    burst_times = np.maximum(burst_times, 1)
    return [{'pid': i+1, 'burst': burst_times[i],
             'priority': int(priorities[i]), 'arrival': arrival_times[i]}
            for i in range(n_processes)]

def extract_exact_features(processes, time_quantum):
    arrival_times   = np.array([p['arrival']  for p in processes])
    burst_times     = np.array([p['burst']    for p in processes])
    priorities      = np.array([p['priority'] for p in processes])
    sorted_arrivals = np.sort(arrival_times)
    return {
        'num_processes':       len(processes),
        'avg_burst_time':      np.mean(burst_times),
        'std_burst_time':      np.std(burst_times),
        'min_burst_time':      np.min(burst_times),
        'max_burst_time':      np.max(burst_times),
        'avg_arrival_time':    np.mean(arrival_times),
        'arrival_spread':      np.max(arrival_times) - np.min(arrival_times),
        'avg_inter_arrival':   np.mean(np.diff(sorted_arrivals)) if len(arrival_times) > 1 else 0,
        'avg_priority':        np.mean(priorities),
        'std_priority':        np.std(priorities),
        'time_quantum':        time_quantum,
        'quantum_to_avg_burst':time_quantum / np.mean(burst_times),
        'burst_variance_ratio':np.std(burst_times) / np.mean(burst_times),
        'total_burst_time':    np.sum(burst_times),
        'system_load':         np.sum(burst_times) / (np.max(arrival_times) + np.sum(burst_times)),
        'expected_penalty_impact': float(np.mean(burst_times) * (11 - np.mean(priorities))),
        'priority_urgency_ratio':  float(np.std(priorities) / (np.mean(priorities) + 0.1)),
    }

def fcfs(processes):
    processes = sorted(processes, key=lambda x: x['arrival'])
    time, wts, tats, pps, rts = 0, [], [], [], []
    for p in processes:
        start = max(time, p['arrival'])
        wt = start - p['arrival']
        wts.append(wt); tats.append(wt + p['burst'])
        pps.append(wt * (11 - p['priority'])); rts.append(wt)
        time = start + p['burst']
    cs = np.mean(pps) + np.mean(rts) * 2
    return np.mean(wts), np.mean(tats), np.mean(pps), np.mean(rts), cs

def sjf(processes):
    time, wts, tats, pps, rts = 0, [], [], [], []
    remaining = sorted(processes, key=lambda x: (x['arrival'], x['burst']))
    while remaining:
        available = [p for p in remaining if p['arrival'] <= time]
        if not available: time = min(p['arrival'] for p in remaining); continue
        nxt = min(available, key=lambda x: x['burst'])
        wt = time - nxt['arrival']
        wts.append(wt); tats.append(wt + nxt['burst'])
        pps.append(wt * (11 - nxt['priority'])); rts.append(wt)
        time += nxt['burst']; remaining.remove(nxt)
    cs = np.mean(pps) + np.mean(rts) * 2
    return np.mean(wts), np.mean(tats), np.mean(pps), np.mean(rts), cs

def priority_scheduling(processes):
    time, wts, tats, pps, rts = 0, [], [], [], []
    remaining = sorted(processes, key=lambda x: (x['arrival'], x['priority']))
    while remaining:
        available = [p for p in remaining if p['arrival'] <= time]
        if not available: time = min(p['arrival'] for p in remaining); continue
        nxt = min(available, key=lambda x: x['priority'])
        wt = time - nxt['arrival']
        wts.append(wt); tats.append(wt + nxt['burst'])
        pps.append(wt * (11 - nxt['priority'])); rts.append(wt)
        time += nxt['burst']; remaining.remove(nxt)
    cs = np.mean(pps) + np.mean(rts) * 2
    return np.mean(wts), np.mean(tats), np.mean(pps), np.mean(rts), cs

def round_robin(processes, quantum):
    time  = 0
    queue = sorted(processes, key=lambda x: x['arrival'])
    waiting_times    = {p['pid']: 0       for p in processes}
    remaining_burst  = {p['pid']: p['burst'] for p in processes}
    last_time        = {p['pid']: p['arrival'] for p in processes}
    priorities       = {p['pid']: p['priority'] for p in processes}
    first_execution  = {p['pid']: -1.0    for p in processes}
    while any(b > 0 for b in remaining_burst.values()):
        executed = False
        for p in queue:
            if remaining_burst[p['pid']] > 0 and p['arrival'] <= time:
                executed = True
                if first_execution[p['pid']] == -1.0:
                    first_execution[p['pid']] = time - p['arrival']
                exec_time = min(quantum, remaining_burst[p['pid']])
                waiting_times[p['pid']] += time - last_time[p['pid']]
                time += exec_time
                remaining_burst[p['pid']] -= exec_time
                last_time[p['pid']] = time
        if not executed:
            future = [p['arrival'] for p in queue if p['arrival'] > time and remaining_burst[p['pid']] > 0]
            time = min(future) if future else time + 1
    turnaround_times  = [waiting_times[p['pid']] + p['burst'] for p in processes]
    priority_penalties= [waiting_times[pid] * (11 - priorities[pid]) for pid in waiting_times]
    response_times    = list(first_execution.values())
    cs = np.mean(priority_penalties) + np.mean(response_times) * 2
    return np.mean(list(waiting_times.values())), np.mean(turnaround_times), np.mean(priority_penalties), np.mean(response_times), cs

# ── API routes ────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    return jsonify({'model_loaded': model is not None, 'error': model_error})

@app.route('/api/simulate', methods=['POST'])
def simulate():
    data         = request.get_json()
    scenario_type= int(data.get('scenario_type', 0))
    n_processes  = int(data.get('n_processes', 8))
    time_quantum = float(data.get('time_quantum', 4.0)) if scenario_type != 3 else 2.0

    processes = generate_processes_by_scenario(n_processes, scenario_type)

    # ── ML prediction ─────────────────────────────────────────────────────────
    if model is not None:
        features      = extract_exact_features(processes, time_quantum)
        feature_df    = pd.DataFrame([features])[scaler.feature_names_in_]
        scaled        = scaler.transform(feature_df)
        pred_label    = model.predict(scaled)[0]
        predicted_algo= le.inverse_transform([pred_label])[0]
    else:
        predicted_algo = "N/A (demo)"

    # ── Run all algorithms ─────────────────────────────────────────────────────
    results = {
        'FCFS':     fcfs(processes),
        'SJF':      sjf(processes),
        'Priority': priority_scheduling(processes),
        'RR':       round_robin(processes, time_quantum),
    }
    best_scheduler = min(results, key=lambda k: results[k][4])

    # ── Build response ─────────────────────────────────────────────────────────
    metrics = {
        algo: {
            'wait':      round(v[0], 3),
            'turnaround':round(v[1], 3),
            'penalty':   round(v[2], 3),
            'response':  round(v[3], 3),
            'composite': round(v[4], 3),
        }
        for algo, v in results.items()
    }

    # ML composite = metric of its chosen algorithm
    ml_algo   = predicted_algo if predicted_algo in metrics else best_scheduler
    ml_metric = metrics.get(ml_algo, metrics[best_scheduler])

    return jsonify({
        'predicted_algo':  predicted_algo,
        'best_scheduler':  best_scheduler,
        'time_quantum':    time_quantum,
        'n_processes':     n_processes,
        'metrics':         metrics,
        'ml_composite':    ml_metric['composite'],
        'processes':       [{'pid': p['pid'], 'burst': round(p['burst'],2),
                             'priority': p['priority'], 'arrival': round(p['arrival'],2)}
                            for p in processes],
    })

@app.route('/api/run_all', methods=['POST'])
def run_all():
    """Run all 4 predefined scenarios and return cumulative totals."""
    scenarios = [
        {'scenario_type': 0, 'name': 'Scenario A: Uniform Spread Load',          'n_processes': 8},
        {'scenario_type': 1, 'name': 'Scenario B: Mixed Burst Distribution',      'n_processes': 10},
        {'scenario_type': 2, 'name': 'Scenario C: Critical Heavyweight Processing','n_processes': 12},
        {'scenario_type': 3, 'name': 'Scenario D: Synchronous High-Concurrency',  'n_processes': 6},
    ]
    cumulative = {a: {'wait':0.0,'response':0.0,'composite':0.0}
                  for a in ['FCFS','SJF','Priority','RR','ML_Dynamic']}
    scenario_results = []

    for sc in scenarios:
        n   = sc['n_processes']
        sct = sc['scenario_type']
        tq  = 2.0 if sct == 3 else float(np.random.uniform(2, 10))
        procs = generate_processes_by_scenario(n, sct)

        results = {
            'FCFS':     fcfs(procs),
            'SJF':      sjf(procs),
            'Priority': priority_scheduling(procs),
            'RR':       round_robin(procs, tq),
        }
        best = min(results, key=lambda k: results[k][4])

        if model is not None:
            features   = extract_exact_features(procs, tq)
            feature_df = pd.DataFrame([features])[scaler.feature_names_in_]
            scaled     = scaler.transform(feature_df)
            pred_label = model.predict(scaled)[0]
            pred_algo  = le.inverse_transform([pred_label])[0]
        else:
            pred_algo = best

        ml_algo = pred_algo if pred_algo in results else best
        metrics = {a: {'wait':round(v[0],3),'turnaround':round(v[1],3),
                       'penalty':round(v[2],3),'response':round(v[3],3),
                       'composite':round(v[4],3)}
                   for a, v in results.items()}

        for algo in ['FCFS','SJF','Priority','RR']:
            cumulative[algo]['wait']      += results[algo][0]
            cumulative[algo]['response']  += results[algo][3]
            cumulative[algo]['composite'] += results[algo][4]

        cumulative['ML_Dynamic']['wait']      += results[ml_algo][0]
        cumulative['ML_Dynamic']['response']  += results[ml_algo][3]
        cumulative['ML_Dynamic']['composite'] += results[ml_algo][4]

        scenario_results.append({
            'name':           sc['name'],
            'predicted_algo': pred_algo,
            'best_scheduler': best,
            'metrics':        metrics,
        })

    return jsonify({'scenarios': scenario_results, 'cumulative': cumulative})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
