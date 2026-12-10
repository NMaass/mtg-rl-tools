#!/usr/bin/env python3
"""Refresh the portable research board. Local documents only; no network or training."""
from pathlib import Path
import json
import csv

ROOT = Path(__file__).resolve().parents[1]
read = lambda path: json.loads(path.read_text())
tasks = read(ROOT / 'task_board.json')
roles = read(ROOT / 'roles.json')
waves = read(ROOT / 'waves.json')
sources = read(ROOT / 'sources/source_register.json')
posts = [read(p) for p in sorted((ROOT / 'message_board/posts').glob('*.json'))]
ids = {t['id']: t for t in tasks}
assert len(ids) == len(tasks), 'Task IDs must be unique'
visited = set()
active = []
def visit(key):
    if key in active:
        raise ValueError('Dependency cycle: ' + ' -> '.join(active + [key]))
    if key in visited:
        return
    active.append(key)
    for dep in ids[key]['dependencies']:
        if dep not in ids:
            raise ValueError(f'{key} references missing task {dep}')
        visit(dep)
    active.pop()
    visited.add(key)
for t in tasks:
    visit(t['id'])
    assert t['owner'] in roles and t['reviewer'] in roles
    t['consumers'] = [x['id'] for x in tasks if t['id'] in x['dependencies']]
for post in posts:
    assert all(t in ids for t in post['task_ids']), post['id']
    assert post['evidence_status'] in ['source_reported','locally_reproduced','inference','hypothesis']
payload = {'tasks': tasks, 'roles': roles, 'waves': waves, 'sources': sources, 'posts': posts}
encoded = json.dumps(payload,ensure_ascii=False).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
template = (ROOT / 'board_template.html').read_text()
assert template.count('__PAYLOAD__') == 1
(ROOT / 'BOARD.html').write_text(template.replace('__PAYLOAD__',encoded))

lines = ['# MTG research task board', '', 'All tasks are planned unless their structured status is updated. A credible negative result can complete a research task. Performance-gain requirements are promotion gates. Stages indicate planning lanes; dependencies and qualified inputs determine readiness.', '']
for role,r in roles.items():
    lines += [f"## {role} — {r['name']}", '', r['purpose'], '']
    for t in [x for x in tasks if x['owner']==role]:
        lines += [f"### {t['id']} — {t['title']}", '', f"**{t['priority']} · Stage {t['wave']} · {t['status']} · Reviewer {t['reviewer']}**", '', '**Question:** '+t['question'], '', '**Dependencies:** '+(', '.join(t['dependencies']) or 'None'), '', '**Inputs**', '']
        lines += ['- '+x for x in t['required_inputs']]
        lines += ['', '**Method**', ''] + [f'{i}. {x}' for i,x in enumerate(t['method'],1)]
        lines += ['', '**Deliverable:** '+t['deliverable'], '', '**Acceptance / promotion**', ''] + ['- '+x for x in t['acceptance']]
        lines += ['', '**Stop or pivot:** '+t['stop_or_pivot'], '', '**Metrics:** '+('; '.join(t['metrics'])), '', '**Expert time:** '+t['expert_time'], '', '**Downstream:** '+(', '.join(t['consumers']) or 'Coordinator synthesis'), '', '**Sources**', '']
        lines += [f'- [Primary source]({u})' for u in t['sources']] or ['- Supplied project findings and shared contracts.']
        lines += ['', '---', '']
(ROOT / 'TASK_BOARD.md').write_text('\n'.join(lines))
fields = ['id','title','owner','priority','wave','status','dependencies','question','required_inputs','method','deliverable','acceptance','stop_or_pivot','metrics','sources','expert_time','reviewer','consumers']
with (ROOT / 'task_board.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader()
    for t in tasks:
        w.writerow({k:' | '.join(t[k]) if isinstance(t[k],list) else t[k] for k in fields})
index=['# Knowledge-board index','','Messages retain their original evidence status. See individual JSON posts for exact fields and source links.','']
for p in posts:
    index += [f"## {p['id']} — {p['title']}", '', f"{p['evidence_status']} · {p['author']} · Tasks: {', '.join(p['task_ids'])}", '', p['claim'], '', '**Limitations:** '+str(p['limitations']), '', '**Consequence:** '+str(p['downstream_consequence']), '']
    for ev in p['evidence']:
        if ev.get('url'): index += [f"- [Source]({ev['url']})"]
    index += ['']
(ROOT / 'message_board/INDEX.md').write_text('\n'.join(index))
print(json.dumps({'tasks':len(tasks),'roles':len(roles),'posts':len(posts),'sources':len(sources),'dag':'valid','output':str(ROOT/'BOARD.html')},indent=2))
