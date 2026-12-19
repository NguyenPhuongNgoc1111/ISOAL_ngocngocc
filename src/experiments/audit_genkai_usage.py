"""Reconstruct personal Genkai usage from saved read-only PJM queries.

This program never connects to Genkai and never submits or cancels jobs.
Rates are applied only to usage overlapping FY2026 (2026-04-01 onward).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import re

TZ = dt.timezone(dt.timedelta(hours=9))
FY_START = dt.datetime(2026, 4, 1, tzinfo=TZ)
ACCOUNTS = {'genkai-bise': ('ku50002315', 'pj25000145'),
            'genkai-uchida': ('ku50002098', 'pj25001010')}
SOURCES = {
    'fees': 'https://www.cc.kyushu-u.ac.jp/scp/services/genkai_fee_list/',
    'resources': 'https://www.cc.kyushu-u.ac.jp/scp/usage/resource_groups/',
    'mig': 'https://www.cc.kyushu-u.ac.jp/scp/system/genkai/software/nvidia/',
    'job_history': 'https://www.cc.kyushu-u.ac.jp/scp/usage/job/',
}
EVIDENCE_FIELDS = ('JOB ID', 'SUB JOB NUM', 'START BULKNO', 'END BULKNO',
                   'JOB NAME', 'JOB MODEL', 'USER', 'GROUP', 'RESOURCE GROUP',
                   'ACCEPT DATE', 'JOB START DATE', 'JOB END DATE', 'STATE',
                   'ELAPSE TIME (LIMIT)', 'ELAPSE TIME (USE)',
                   'CPU NUM (REQUIRE)', 'CPU NUM (ALLOC)', 'CPU NUM (USE)',
                   'NODE NUM (REQUIRE)', 'NODE NUM (ALLOC)', 'NODE NUM (USE)',
                   'VNODE NUM (REQUIRE)', 'VNODE NUM (ALLOC)',
                   'VNODE MEMORY SIZE (ALLOC)', 'PJSUB DIRECTORY',
                   'STANDARD OUT FILE', 'STANDARD ERR FILE')


def date(value):
    return dt.datetime.strptime(value, '%Y/%m/%d %H:%M:%S').replace(tzinfo=TZ) if value != '-' else None


def seconds(value):
    match = re.search(r'\((\d+)\)', value)
    if match:
        return int(match[1])
    assert value == '-', value
    return 0


def table_seconds(value):
    if value == '-':
        return 0
    hh, mm, ss = map(int, value.split(':'))
    return hh * 3600 + mm * 60 + ss


def parse_stat_blocks(text):
    parsed = []
    for block in text.split('[Job Statistical Information]')[1:]:
        # Node sections repeat CPU keys; only read the job-level aggregate.
        head = block.split('[Node Statistical Information]')[0]
        fields = {}
        for line in head.splitlines():
            match = re.match(r'^ ([A-Z][A-Z0-9_ ()/.-]+?)\s+: (.*)$', line)
            if match:
                fields.setdefault(match[1].strip(), match[2].strip())
        parsed.append(fields)
    return parsed


def read_table(text):
    lines = text.splitlines()
    header = lines[0].split('|')[1:]
    assert header[0] == 'JOB_ID'
    rows = [dict(zip(header, line.split('|')[1:])) for line in lines[1:] if line.startswith('|')]
    assert len(rows) == len({row['JOB_ID'] for row in rows})
    return {row['JOB_ID']: row for row in rows}


def allocation(fields, elapsed):
    group = fields['RESOURCE GROUP']
    cpu = int(fields['CPU NUM (ALLOC)']) if fields['CPU NUM (ALLOC)'].isdigit() else None
    nodes = int(fields['NODE NUM (ALLOC)']) if fields['NODE NUM (ALLOC)'].isdigit() else None
    if not elapsed:
        return dict(rate=0.0, allocated_nodes=nodes, allocated_cpus=cpu,
                    full_gpu_equivalents=0.0, resource_basis='never_ran_or_zero_elapsed')
    assert cpu is not None or nodes is not None, fields['JOB ID']
    if group in ('b-batch-mig', 'b-inter-mig'):
        assert cpu % 4 == 0
        slices = cpu // 4
        rate, gpu, basis = 120 * slices / 28, slices / 7, f'{slices} MIG slices'
    elif group in ('b-batch', 'b-inter'):
        assert nodes is not None or cpu % 30 == 0
        gpu = nodes * 4 if nodes is not None else cpu / 30
        rate, basis = gpu * 30, f'{gpu:g} B GPUs'
    elif group in ('c-batch', 'c-inter'):
        assert nodes is not None or cpu % 14 == 0
        gpu = nodes * 8 if nodes is not None else cpu / 14
        rate, basis = gpu * 40, f'{gpu:g} C GPUs'
    elif group in ('a-batch', 'a-inter'):
        rate, gpu = (nodes * 30 if nodes is not None else cpu * 30 / 120), 0.0
        basis = f'{nodes:g} A nodes' if nodes is not None else f'{cpu} A CPU cores'
    else:
        raise ValueError(f'Unverified resource rate: {group}')
    return dict(rate=rate, allocated_nodes=nodes, allocated_cpus=cpu,
                full_gpu_equivalents=gpu, resource_basis=basis)


def folder_from_paths(fields, user, project):
    # Job submission may occur from $HOME; the output path can identify the work.
    for key in ('STANDARD OUT FILE', 'PJSUB DIRECTORY', 'STANDARD ERR FILE'):
        path = fields.get(key, '')
        match = re.search(r'/(?:home|fast)/' + re.escape(project) + '/' + re.escape(user) + r'/([^/]+)', path)
        if match:
            return match[1]
    return 'unidentified'


def period_usage(row, start, end):
    if not row['_start'] or not row['run_seconds']:
        return 0.0
    finish = row['_end']
    assert finish is not None and finish >= row['_start']
    overlap = max(0.0, (min(finish, end) - max(row['_start'], start)).total_seconds())
    span = (finish - row['_start']).total_seconds()
    # PJM's inclusive second can differ from END-START by one second.
    ratio = min(1.0, overlap / span) if span > 0 else float(start <= row['_start'] < end)
    return row['run_seconds'] * ratio


def dump_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row if not k.startswith('_')))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def receipt_metadata(src):
    mapping = {}
    for path in (src / 'result').rglob('*receipt*.json'):
        try:
            receipt = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(receipt, dict):
            continue
        entries = receipt.get('submitted_jobs', {})
        for job in receipt.get('jobs', receipt.get('new_jobs', [])):
            if not isinstance(job, dict):
                continue
            entry = entries.get(job.get('key'), {}) if isinstance(entries, dict) else {}
            job_id = entry.get('job_id') if isinstance(entry, dict) else entry
            job_id = job_id or job.get('job_id')
            if job_id:
                mapping[str(job_id)] = dict(key=job.get('key', ''), output_dir=job.get('output_dir', ''),
                                           receipt=str(path.relative_to(src)))
    return mapping


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw = {account: json.loads(path.read_text()) for account, path in
           (('genkai-bise', args.bise), ('genkai-uchida', args.uchida))}
    cutoff = min(dt.datetime.fromisoformat(data['checked_at']) for data in raw.values())
    periods = {'FY2026': (FY_START, cutoff),
               '2026-12': (dt.datetime(2026, 12, 1, tzinfo=TZ), cutoff),
               'last_14_days': (cutoff - dt.timedelta(days=14), cutoff)}
    metadata = receipt_metadata(Path(__file__).resolve().parents[1])
    rows, evidence, validation = [], [], {}
    for account, data in raw.items():
        user, project = ACCOUNTS[account]
        for key in ('expanded_data_365', 'statistics_365'):
            assert data[key]['returncode'] == 0
        table = read_table(data['expanded_data_365']['stdout'])
        stats = parse_stat_blocks(data['statistics_365']['stdout'])
        assert len(stats) == len(table) == len({v['JOB ID'] for v in stats})
        assert all(v['USER'] == user and v['GROUP'] == project for v in stats)
        parents = {v['JOB ID']: v for v in stats if v['JOB MODEL'] == 'BU' and '[' not in v['JOB ID']}
        child_counts = collections.Counter(v['JOB ID'].split('[')[0] for v in stats if '[' in v['JOB ID'])
        for job_id, parent in parents.items():
            lo, hi = int(parent['START BULKNO']), int(parent['END BULKNO'])
            assert child_counts[job_id] == hi - lo + 1, ('Missing bulk children', account, job_id)
        positive, zero = 0, 0
        for fields in stats:
            job_id = fields['JOB ID']
            parent = job_id in parents
            elapsed = seconds(fields['ELAPSE TIME (USE)'])
            assert elapsed == table_seconds(table[job_id]['ELAPSE_TIM']), (account, job_id)
            evidence.append(dict(account=account, is_bulk_parent_excluded=parent,
                                 fields={k: fields[k] for k in EVIDENCE_FIELDS if k in fields}))
            if parent:
                continue
            start, end = date(fields['JOB START DATE']), date(fields['JOB END DATE'])
            if elapsed:
                positive += 1
                assert start and end and abs((end - start).total_seconds() - elapsed) <= 2, (job_id, start, end, elapsed)
            else:
                zero += 1
            allocation_info = allocation(fields, elapsed)
            matched = metadata.get(job_id, metadata.get(job_id.split('[')[0], {}))
            row = dict(account=account, user=user, project=project, job_id=job_id,
                       job_name=fields['JOB NAME'], model=fields['JOB MODEL'], state=fields['STATE'],
                       reason=table[job_id]['REASON'], start_JST=start.isoformat() if start else '',
                       end_JST=end.isoformat() if end else '', accept_JST=fields['ACCEPT DATE'],
                       run_seconds=elapsed, run_hours=elapsed / 3600,
                       limit_hours=seconds(fields['ELAPSE TIME (LIMIT)']) / 3600,
                       resource_group=fields['RESOURCE GROUP'],
                       allocated_nodes=allocation_info['allocated_nodes'], allocated_cpus=allocation_info['allocated_cpus'],
                       resource_basis=allocation_info['resource_basis'],
                       full_gpu_equivalents=allocation_info['full_gpu_equivalents'],
                       point_rate_per_hour=allocation_info['rate'],
                       workload_folder=folder_from_paths(fields, user, project),
                       scientific_config=matched.get('key', ''),
                       submission_directory=fields['PJSUB DIRECTORY'], stdout_path=fields['STANDARD OUT FILE'],
                       receipt=matched.get('receipt', ''), _start=start, _end=end)
            for name, (begin, finish) in periods.items():
                part = period_usage(row, begin, finish)
                row[name + '_run_hours'] = part / 3600
                row[name + '_estimated_points'] = part / 3600 * row['point_rate_per_hour']
            accept = date(fields['ACCEPT DATE'])
            if row['FY2026_run_hours'] or (accept and accept >= FY_START):
                rows.append(row)
        validation[account] = dict(checked_at=data['checked_at'], expanded_rows=len(stats),
            bulk_parents_excluded=len(parents), leaf_jobs=len(stats) - len(parents),
            positive_runtime_leaf_jobs=positive, zero_runtime_leaf_jobs=zero,
            full_username_and_group_verified=True, bulk_children_complete=True,
            runtime_independently_matches_table=True, endpoint_duration_matches_within_two_seconds=True,
            source_sha256={key: hashlib.sha256(data[key]['stdout'].encode()).hexdigest()
                           for key in ('expanded_data_365', 'statistics_365')})
    assert len(rows) == len({(row['account'], row['job_id']) for row in rows})
    assert all(row['2026-12_estimated_points'] <= row['FY2026_estimated_points'] + 1e-8 for row in rows)
    assert all(row['last_14_days_estimated_points'] <= row['2026-12_estimated_points'] + 1e-8 for row in rows)
    def summarize(selected, name, label):
        positive = [r for r in selected if r[name + '_run_hours'] > 0]
        return dict(period=name, account=label, executed_jobs_or_subjobs=len(positive),
                    allocated_job_hours=sum(r[name + '_run_hours'] for r in positive),
                    full_gpu_equivalent_hours=sum(r[name + '_run_hours'] * r['full_gpu_equivalents'] for r in positive),
                    estimated_points=sum(r[name + '_estimated_points'] for r in positive))
    summary = [summarize([r for r in rows if r['account'] == a], name, a)
               for name in periods for a in ACCOUNTS]
    summary += [summarize(rows, name, 'TOTAL') for name in periods]
    monthly = []
    by_workload = []
    for month in range(4, 13):
        begin = dt.datetime(2026, month, 1, tzinfo=TZ)
        finish = dt.datetime(2026, month + 1, 1, tzinfo=TZ) if month < 12 else cutoff
        for account in ACCOUNTS:
            selected = [r for r in rows if r['account'] == account]
            monthly.append(dict(month=f'2026-{month:02}', account=account,
                executed_jobs_or_subjobs=sum(period_usage(r, begin, finish) > 0 for r in selected),
                estimated_points=sum(period_usage(r, begin, finish) / 3600 * r['point_rate_per_hour'] for r in selected)))
    for name in periods:
        grouped = collections.defaultdict(list)
        for row in rows:
            if row[name + '_run_hours']:
                grouped[(row['account'], row['workload_folder'], row['resource_group'])].append(row)
        for (account, folder, group), selected in grouped.items():
            by_workload.append(dict(summarize(selected, name, account), workload_folder=folder, resource_group=group))
    for account in ACCOUNTS:
        total = sum(r['estimated_points'] for r in monthly if r['account'] == account)
        expected = next(r['estimated_points'] for r in summary if r['account'] == account and r['period'] == 'FY2026')
        assert abs(total - expected) < 1e-6
    # Known never-started 34-hour job must contribute exactly zero.
    queued_cancelled = next(r for r in rows if r['account'] == 'genkai-bise' and r['job_id'] == '7848947')
    assert queued_cancelled['run_seconds'] == queued_cancelled['FY2026_estimated_points'] == 0
    dump_csv(output / 'job_usage.csv', sorted(rows, key=lambda r: (r['account'], r['start_JST'], r['job_id'])))
    dump_csv(output / 'monthly_usage.csv', monthly)
    dump_csv(output / 'workload_usage.csv', sorted(by_workload, key=lambda r: (r['period'], -r['estimated_points'])))
    project_history = {a: json.loads(raw[a]['point_project_history']['stdout']) for a in ACCOUNTS}
    report = dict(checked_at=cutoff.isoformat(), scope='Only the two specified personal accounts; reconstructed compute-point estimates.',
                  periods={name: [begin.isoformat(), finish.isoformat()] for name, (begin, finish) in periods.items()},
                  summary=summary, monthly=monthly, by_workload=by_workload, validation=validation,
                  project_point_history_not_personal_usage=project_history, sources=SOURCES,
                  rates=dict(A_node_hour=30, B_node_hour=120, B_GPU_hour=30,
                             B_MIG_slice_hour=30 / 7, C_GPU_hour=40),
                  allocation_rows_exported=len(rows), official_per_user_settlement=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with gzip.open(output / 'source_statistics.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(evidence, stream)
    text = ['# Thống kê sử dụng Genkai của hai tài khoản', '',
            f'Kiểm tra: {cutoff.isoformat()} (JST).', '',
            '**Đây là point tính lại từ tài nguyên được cấp và thời gian RUN của PJM; chưa phải số quyết toán cá nhân do trung tâm xác nhận.**', '',
            'Chỉ tính `ku50002315 / pj25000145` (Bise) và `ku50002098 / pj25001010` (Uchida). Không gán tổng point của project cho cá nhân.', '']
    for name, title in [('2026-12', 'Từ 01/12/2026 đến thời điểm kiểm tra'),
                        ('last_14_days', '14 ngày gần nhất'),
                        ('FY2026', 'Năm tài chính 2026: từ 01/04/2026')]:
        text += ['## ' + title, '', '| Tài khoản | Job/subjob thực sự RUN | Point ước tính | Man point |',
                 '|---|---:|---:|---:|']
        for row in [r for r in summary if r['period'] == name]:
            text.append(f"| {row['account']} | {row['executed_jobs_or_subjobs']:,} | {row['estimated_points']:,.2f} | {row['estimated_points'] / 10000:.2f} |")
        text += ['']
    text += ['## Cách tính và kiểm tra', '',
             '- Dùng `pjstat -H day=365 -E -S` và đối chiếu với bản dữ liệu phân cột `-E -v --data`.',
             '- Dùng `ELAPSE TIME (USE)`, không dùng thời hạn đăng ký để tính point.',
             '- Chỉ cộng job thường và từng subjob. Loại dòng cha bulk để không cộng hai lần; đã kiểm tra đủ số child trong dải bulk.',
             '- Một job resume có Job ID mới được tính riêng: cả hai lần chạy đều dùng tài nguyên.',
             '- Job bị huỷ khi QUE, chưa RUN, có thời gian dùng bằng 0 và point tính bằng 0.',
             '- Dùng tài nguyên thực sự được cấp, không dùng mức hoạt động GPU. GPU utilization lịch sử chưa được kiểm toán trong báo cáo này.',
             '- Nếu job chạy qua ranh giới tháng, phân bổ runtime theo phần giao thời gian START–END; có thể có sai số một giây ở thời điểm biên.',
             '- Đơn giá đã xác minh cho FY2026: A 30 pt/node-giờ; B 120 pt/node-giờ = 30 pt/GPU-giờ; MIG bằng 1/7 GPU B; C 40 pt/GPU-giờ.',
             '- Chưa thể xác nhận các điều chỉnh hạch toán, làm tròn hoặc bản ghi đã bị trung tâm xoá. Báo cáo không xếp hạng các user khác.', '',
             '## Tệp', '',
             '- [Từng job/subjob](job_usage.csv)', '- [Theo tháng](monthly_usage.csv)',
             '- [Theo thư mục công việc và loại tài nguyên](workload_usage.csv)',
             '- [Tổng hợp và kết quả kiểm tra máy đọc được](summary.json)',
             '- [Bản thống kê PJM làm bằng chứng, có cả dòng bulk bị loại khỏi phép cộng](source_statistics.json.gz)', '',
             'Tên thư mục công việc được nhận diện từ stdout/đường dẫn submit; đây không phải đánh giá mức cần thiết của thí nghiệm.', '',
             '## Nguồn quy định', '']
    text.extend(f'- [{key}]({url})' for key, url in SOURCES.items())
    (output / 'usage_summary.md').write_text('\n'.join(text) + '\n')
    print(json.dumps(dict(output=str(output.resolve()), summary=summary, validation=validation), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bise', type=Path, required=True)
    parser.add_argument('--uchida', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
