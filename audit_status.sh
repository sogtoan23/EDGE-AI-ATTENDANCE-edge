#!/usr/bin/env bash
/usr/bin/python3 - << 'PYEOF'
import json, os, re

q_path = os.path.expanduser('~/EDGE-AI-ATTENDANCE-edge/offline_attendance_queue.json')
c_path = os.path.expanduser('~/EDGE-AI-ATTENDANCE-edge/session_punch_cache.json')
log_path = os.path.expanduser('~/edge_project.log')

pending = json.load(open(q_path, encoding='utf-8')) if os.path.exists(q_path) else []
cache = json.load(open(c_path, encoding='utf-8')) if os.path.exists(c_path) else {}

net_events = []
offline_records = []
if os.path.exists(log_path):
    for line in open(log_path, encoding='utf-8', errors='replace'):
        if '[NET | OFFLINE]' in line:
            m = re.search(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]', line)
            if m:
                net_events.append(f"Mat mang : {m.group(1)}")
        elif '[NET | ONLINE]' in line:
            m = re.search(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]', line)
            if m:
                net_events.append(f"Co mang  : {m.group(1)}")
        if 'OFFLINE PUNCH' in line or 'Lưu Offline' in line:
            offline_records.append(line.strip())

# Bo sung cac ban ghi offline dang luu trong session_punch_cache.json
for key, rec in cache.items():
    if isinstance(rec, dict) and (rec.get('status') == 'offline' or 'Offline' in str(rec.get('result_status', ''))):
        entry = f"[Cache] {key} - {rec.get('full_name', '')} ({rec.get('result_status', 'Offline')})"
        if not any(key.split(':')[-1] in r for r in offline_records):
            offline_records.append(entry)

print('1. LICH SU MAT / CO MANG:')
if net_events:
    for ev in net_events[-6:]:
        print(f'   - {ev}')
else:
    print('   - Chua ghi nhan lan mat mang nao')

print(f'\n2. DIEM DANH LUC OFFLINE: {len(offline_records)} luot')
for r in offline_records[-10:]:
    print(f'   - {r}')
for item in pending:
    print(f'   - [Dang cho gui] ID: {item.get("student_id")} | Luc: {item.get("timestamp")}')

print('\n3. TRANG THAI UPLOAD SERVER:')
if len(pending) == 0:
    print('   - DA UPLOAD HET (0 ban ghi ton trong hang doi)')
else:
    print(f'   - CHUA HET: Con {len(pending)} ban ghi dang cho co mang de gui')
PYEOF
