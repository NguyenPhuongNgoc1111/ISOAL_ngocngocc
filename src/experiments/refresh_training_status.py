"""Read existing Genkai results and queues; never submit, cancel, or alter jobs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import collections
import csv
import datetime
import json
import re
import statistics
import subprocess
from zoneinfo import ZoneInfo

SRC = Path(__file__).resolve().parents[1]
BASE = SRC / 'result/open_vlm/control'
SNAPSHOT = BASE / 'all_results_latest.json'
ROOTS = {'genkai-bise': '/home/pj25000145/ku50002315/ICIP_4/src',
         'genkai-uchida': '/home/pj25001010/ku50002098/ICIP_4/src'}

REMOTE = r'''
from pathlib import Path
import csv,datetime,json,os,re,subprocess
from zoneinfo import ZoneInfo
payload=json.loads(PAYLOAD)
root=Path.home()/'ICIP_4/src'
env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONNOUSERSITE')}
p=subprocess.run(['pjstat','-v'],env=env,capture_output=True,text=True,check=True,timeout=30)
scheduler={}
for line in p.stdout.splitlines():
 w=line.split()
 if len(w)>3 and w[0].isdigit():scheduler[w[0]]=dict(name=w[1],state=w[3],line=line)
result=dict(account=payload['account'],checked_at=datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),scheduler=scheduler,training=[])
for meta in payload['paths']:
 file=root/meta['path'];out=file.parent
 item=dict(account=payload['account'],path=meta['path'],rows=[],updated_at=None,latest_checkpoint=False,completion_audit=None)
 if file.is_file():
  try:
   with file.open(newline='') as stream:item['rows']=list(csv.DictReader(stream))
   item['updated_at']=datetime.datetime.fromtimestamp(file.stat().st_mtime,ZoneInfo('Asia/Tokyo')).isoformat()
  except Exception as exc:item['read_error']=str(exc)
 for name in ('latest.pt','final_best.pt'):
  checkpoint=out/'checkpoints'/name
  if checkpoint.is_file() and checkpoint.stat().st_size>0:item['latest_checkpoint']=True
 for name in ('conventional_completion_audit.json','matched_completion_audit.json','validation_completion_audit.json','parallel_completion_audit.json'):
  audit=out/name
  if audit.is_file():
   try:item['completion_audit']=json.loads(audit.read_text());break
   except Exception:pass
 ids=[j for j in meta.get('allocations',[]) if j['job_id'] in scheduler]
 item['active_jobs']=[dict(j,**scheduler[j['job_id']]) for j in ids]
 if any(j['state']=='RUN' for j in item['active_jobs']):
  for job in item['active_jobs']:
   if job['state']!='RUN':continue
   candidates=[]
   if job.get('job_path') and Path(job['job_path']).is_file():
    script=Path(job['job_path']).read_text()
    candidates += [Path(x) for x in re.findall(r'^#PJM\s+-o\s+(.*)$',script,re.M)]
   if job.get('log_path'):candidates.append(Path(job['log_path']))
   if job.get('control'):candidates.append(Path(job['control'])/'job.out')
   for log in candidates:
    if not log.is_file():continue
    with log.open('rb') as stream:
     stream.seek(max(0,log.stat().st_size-80000));tail=stream.read().decode(errors='replace').replace('\r','\n')
    item['log_path']=str(log)
    item['log_updated_at']=datetime.datetime.fromtimestamp(log.stat().st_mtime,ZoneInfo('Asia/Tokyo')).isoformat()
    item['progress_tail']=[line for line in tail.splitlines() if any(s in line for s in ('Round:','Current loop','Current stage','Current epoch','test accuracy:','PARALLEL_VCR_PROGRESS','Traceback','OutOfMemoryError'))][-8:]
    break
 if item['rows'] or item['active_jobs']:result['training'].append(item)
print(json.dumps(result))
'''


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.atomic_tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def classify(path):
    parts = Path(path).parts
    if len(parts) < 5 or parts[1] != 'B_100' or parts[2] not in ('mammal', 'insect_mini'):
        return None
    match = re.search(r'/validation_5pct_seed42/round0_fraction_0p(\d+)_seed17/', path)
    seed = re.search(r'/seed(\d+)/round_metrics.csv$', path)
    if not match or not seed:
        return None
    dataset, family, percent = parts[2], parts[3], int(match[1])
    if family == 'Conventional':
        method = {'random': 'Random', 'least_confidence': 'MaxConf', 'margin': 'Margin',
                  'entropy': 'Entropy', 'coreset': 'Coreset', 'badge': 'BADGE', 'albl': 'ALBL'}.get(parts[4])
        group = 'Conventional_R0_%dpct' % percent
    elif family == 'ISOAL':
        group, method = 'Matched_R0_%dpct' % percent, 'ISOAL'
    elif family == 'Human_full_VLM_weak':
        group = 'Matched_R0_%dpct' % percent
        method = 'ICIP w/o T' if '/w_o_T/' in path else 'ICIP + T'
    elif family == 'Ours':
        cost = re.search(r'/cost_1_(\d+)/', path)
        if not cost:
            return None
        denominator = int(cost[1])
        if denominator == 50:
            group, method = 'R0_sweep', ('Ours w/o T' if '/w_o_T/' in path else 'Ours + T')
        else:
            group, method = 'Matched_R0_%dpct' % percent, 'Ours + T, cost 1/%d' % denominator
    else:
        return None
    if not method:
        return None
    return dict(dataset=dataset, group=group, method=method, R0_percent=percent, training_seed=int(seed[1]))


def main():
    before = json.loads(SNAPSHOT.read_text())
    stamp = datetime.datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
    archive = BASE / 'training_snapshots' / (stamp + '_before.json')
    save(archive, before)
    targets = {account: {} for account in ROOTS}

    def register(output, job=None, job_id=None, account=None):
        output = output.removesuffix('/round_metrics.csv')
        for candidate, root in ROOTS.items():
            if output.startswith(root + '/'):
                account, output = candidate, output[len(root) + 1:]
                break
        if account not in ROOTS or not output.startswith('result/B_'):
            return
        path = output + '/round_metrics.csv'
        item = targets[account].setdefault(path, dict(path=path, allocations=[]))
        if job and job_id:
            allocation = {k: job[k] for k in ('key', 'job_path', 'log_path', 'control') if job.get(k)}
            allocation['job_id'] = str(job_id)
            if allocation not in item['allocations']:
                item['allocations'].append(allocation)

    for record in before['training']:
        register(record['path'], account=record.get('account', 'genkai-bise'))
    receipts = list(before.get('receipts', {}).values())
    control = SRC / 'result/B_100/control/validation_5pct_seed42'
    paths = list(control.glob('*/submission_receipt.json'))
    paths += [control / 'uchida_mammal_insect_4gpu/revisions/72h/submission_receipt.json',
              SRC / 'result/B_100/control/conventional_bbatch_3h_20261201/bise/submission_receipt.json']
    for path in paths:
        if path.is_file():
            receipts.append(json.loads(path.read_text()))
    for receipt in receipts:
        if receipt.get('results_archived') or receipt.get('status') in ('SUPERSEDED_BY_BISE', 'SUPERSEDED_BY_3H'):
            continue
        entries = receipt.get('submitted_jobs', {})
        for job in receipt.get('jobs', receipt.get('new_jobs', [])):
            if not job.get('output_dir'):
                continue
            entry = entries.get(job.get('key'), {})
            job_id = entry.get('job_id') if isinstance(entry, dict) else entry
            register(job['output_dir'], job, job_id or job.get('job_id'), job.get('account', receipt.get('account')))

    def fetch(account):
        payload = json.dumps(dict(account=account, paths=list(targets[account].values())))
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=5',
                   '-o', 'ServerAliveCountMax=2', '-o', 'HostName=133.5.4.131',
                   '-o', 'HostKeyAlias=genkai.hpc.kyushu-u.ac.jp']
        if account == 'genkai-uchida':
            command += ['-o', 'IdentityAgent=/run/user/1001/gcr/ssh']
        command += [account, 'python3 -']
        response = subprocess.run(command, input=REMOTE.replace('PAYLOAD', repr(payload)),
                                  text=True, capture_output=True, timeout=180)
        if response.returncode:
            raise RuntimeError(account + ': ' + response.stderr[-2000:])
        return json.loads(response.stdout)

    with ThreadPoolExecutor(max_workers=2) as pool:
        snapshots = list(pool.map(fetch, ROOTS))
    observations = [r for snapshot in snapshots for r in snapshot['training']]
    previous = {(r.get('account', 'genkai-bise'), r['path']):
                {int(x['round']): float(x['test_accuracy']) for x in r['rows']} for r in before['training']}
    changes = []
    for record in observations:
        old = previous.get((record['account'], record['path']), {})
        for row in record['rows']:
            round_id, accuracy = int(row['round']), float(row['test_accuracy'])
            if old.get(round_id) != accuracy:
                changes.append(dict(account=record['account'], source=record['path'], round=round_id,
                                    test_accuracy=accuracy, updated_at=record['updated_at']))
    before['training'] = [dict(r, budget=int(Path(r['path']).parts[1][2:])) for r in observations if r['rows']]
    before['scheduler'] = {job_id: dict(value, account=snapshot['account'], job_id=job_id)
                           for snapshot in snapshots for job_id, value in snapshot['scheduler'].items()}
    before['account_checked_at'] = {r['account']: r['checked_at'] for r in snapshots}
    before['checked_at'] = max(before['account_checked_at'].values())
    before['latest_new_training_results'] = changes
    save(SNAPSHOT, before)

    selected = {}
    for record in observations:
        meta = classify(record['path'])
        if not meta:
            continue
        key = tuple(meta[k] for k in ('dataset', 'group', 'method', 'R0_percent', 'training_seed'))
        ranking = lambda r: (len(r['rows']), bool(r['completion_audit']),
                             r['account'] == 'genkai-uchida', r['updated_at'] or '')
        if key not in selected or ranking(record) > ranking(selected[key]):
            selected[key] = dict(record, **meta)
    buckets = collections.defaultdict(list)
    for key, record in selected.items():
        buckets[key[:-1]].append(record)
    summary = []
    for key, runs in sorted(buckets.items()):
        row = dict(dataset=key[0], group=key[1], method=key[2], R0_percent=key[3])
        for round_id in range(6):
            values = [float(x['test_accuracy']) for r in runs for x in r['rows'] if int(x['round']) == round_id]
            row['R%d_mean' % round_id] = statistics.mean(values) if values else None
            row['R%d_n' % round_id] = len(values)
        row['complete_seeds'] = sum(sorted({int(x['round']) for x in r['rows']}) == list(range(6))
                                    and bool(r['completion_audit']) and r['latest_checkpoint'] for r in runs)
        row['RUN'] = sum(any(j['state'] == 'RUN' for j in r['active_jobs']) for r in runs)
        row['QUE'] = sum(any(j['state'] == 'QUE' for j in r['active_jobs']) for r in runs)
        summary.append(row)
    output = SRC / 'result/graph/summary/latest_training'
    report = dict(checked_at=before['checked_at'], account_checked_at=before['account_checked_at'],
                  previous_snapshot=str(archive), changes=changes, summary=summary, runs=list(selected.values()),
                  scheduler_counts={r['account']: dict(collections.Counter(j['state'] for j in r['scheduler'].values())) for r in snapshots})
    save(output / 'postmaintenance_results_latest.json', report)
    fields = list(dict.fromkeys(k for row in summary for k in row))
    with (output / 'postmaintenance_results_latest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(summary)
    print('CHECKED', report['checked_at'], 'SCHEDULER', json.dumps(report['scheduler_counts']))
    print('NEW_ROUND_RECORDS', len(changes))
    print('NEW_AFTER_REOPENING', json.dumps([r for r in changes if r.get('updated_at', '') >= '2026-12-09']))
    for row in summary:
        if row['group'].startswith('Conventional_R0_') or row['RUN']:
            print('SUMMARY', json.dumps(row))


if __name__ == '__main__':
    main()
