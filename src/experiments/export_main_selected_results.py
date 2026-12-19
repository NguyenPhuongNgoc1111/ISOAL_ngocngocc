"""Export the selected four-dataset results without changing any training jobs."""
from pathlib import Path
import csv
import json
import math
import statistics


SRC = Path(__file__).resolve().parents[1]
LATEST = SRC / 'result/graph/summary/latest_training'
OUTPUT = SRC / 'result/graph/summary/main_R0_10_10_5_5'
SCOPE = [('cub200', 'CUB200', 10), ('aircraft', 'FGVC-Aircraft', 10),
         ('mammal', 'Mammal (iNat21)', 5), ('insect_mini', 'Insect-mini (iNat21)', 5)]
METHODS = [(name, name, 'none', None) for name in
           ('Random', 'MaxConf', 'Margin', 'Entropy', 'Coreset', 'BADGE', 'ALBL', 'ISOAL')]
METHODS += [('VF+VW w/o T', 'VF+VW', 'none', 50),
            ('VF+VW + T', 'VF+VW', 'R0', 50),
            ('ICIP w/o T', 'ICIP', 'none', 50),
            ('ICIP + T', 'ICIP', 'R0', 50),
            ('Ours w/o T', 'Ours', 'none', 50),
            ('Ours + T', 'Ours', 'R0', 50)]
GROUP_KEYS = ('dataset', 'section', 'method', 'transition', 'alpha', 'VLM_cost_denominator')


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def score(row, index):
    key = f'R{index}'
    if row is None or not row[key + '_n']:
        return '—'
    value = f"{row[key + '_mean']:.2f} ± {row[key + '_std_population']:.2f}"
    if row[key + '_n'] < 3:
        value += f" (n={row[key + '_n']})"
    return value


def main():
    combined = json.loads((LATEST / 'four_datasets_all_results_latest.json').read_text())
    raw = json.loads((SRC / 'result/open_vlm/control/all_results_latest.json').read_text())
    assert combined['checked_at'] == raw['checked_at']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lookup = {(x['account'], x['path']): x for x in raw['training']}

    def find(dataset, pct, method, transition, cost):
        matches = [x for x in combined['summary']
                   if x['dataset'] == dataset and x['budget'] == 100
                   and x['section'] == f'current_R0_{pct}pct' and x['method'] == method
                   and x['transition'] == transition and x['VLM_cost_denominator'] == cost
                   and (transition == 'none' or x['alpha'] == 0.0)]
        assert len(matches) <= 1
        return matches[0] if matches else None

    selected, all_seeds, unfinished, missing = {}, {}, [], []
    datasets = []
    for dataset, title, pct in SCOPE:
        text = [f'## {title} — R0={pct}%', '',
                '### So sánh các method, cost VLM=1/50', '',
                '| Method | R0 | R1 | R2 | R3 | R4 | R5 |',
                '|---|---|---|---|---|---|---|']
        specs = list(METHODS)
        specs += [('Ours + T, cost 1/20', 'Ours', 'R0', 20),
                  ('Ours + T, cost 1/100', 'Ours', 'R0', 100)]
        for label, method, transition, cost in specs:
            row = find(dataset, pct, method, transition, cost)
            if row is None:
                missing.append(dict(dataset=dataset, R0_percent=pct, method=method,
                                    transition=transition, VLM_cost_denominator=cost,
                                    status='no_matching_current_result_or_submitted_run'))
                if (label, method, transition, cost) in METHODS:
                    text.append('| ' + label + ' | ' + ' | '.join(['—'] * 6) + ' |')
                continue
            key = tuple(row[k] for k in GROUP_KEYS)
            selected[key] = dict(row, display_method=label)
            seed_rows = [x for x in combined['per_seed']
                         if tuple(x[k] for k in GROUP_KEYS) == key]
            assert {x['training_seed'] for x in seed_rows} == {0, 1, 2}
            for i in range(6):
                values = [x[f'R{i}'] for x in seed_rows if x[f'R{i}'] is not None]
                assert len(values) == row[f'R{i}_n']
                if values:
                    assert math.isclose(statistics.mean(values), row[f'R{i}_mean'], abs_tol=1e-8)
                    assert math.isclose(statistics.pstdev(values), row[f'R{i}_std_population'], abs_tol=1e-8)
            for seed_row in seed_rows:
                seed_key = key + (seed_row['training_seed'],)
                assert seed_key not in all_seeds
                all_seeds[seed_key] = seed_row
                completed = [i for i in range(6) if seed_row[f'R{i}'] is not None]
                if completed == list(range(6)):
                    continue
                source = lookup.get((seed_row['account'], seed_row['path']), {})
                active = source.get('active_jobs', [])
                unfinished.append(dict(dataset=dataset, R0_percent=pct, method=label,
                    training_seed=seed_row['training_seed'], completed_rounds=completed,
                    account=seed_row['account'], path=seed_row['path'],
                    active_jobs=[{k: job.get(k) for k in ('job_id', 'name', 'state', 'line')}
                                 for job in active], progress_tail=source.get('progress_tail', [])))
            if (label, method, transition, cost) in METHODS:
                text.append('| ' + label + ' | ' + ' | '.join(score(row, i) for i in range(6)) + ' |')

        text += ['', '### Cost sweep — Ours + T, α=0.0', '',
                 '| Cost VLM | R0 | R1 | R2 | R3 | R4 | R5 |',
                 '|---|---|---|---|---|---|---|']
        for cost in (20, 50, 100):
            row = find(dataset, pct, 'Ours', 'R0', cost)
            text.append(f'| 1/{cost} | ' + ' | '.join(score(row, i) for i in range(6)) + ' |')
        outstanding = [x for x in unfinished if x['dataset'] == dataset]
        if outstanding:
            text += ['', '### Các run chưa hoàn thành', '',
                     '| Method | Seed | Đã có round | Job ID | Trạng thái |',
                     '|---|---|---|---|---|']
            for item in outstanding:
                active = item['active_jobs']
                ids = ', '.join(j['job_id'] for j in active) or '—'
                states = ', '.join(j['state'] for j in active) or 'Không có RUN/QUE'
                text.append('| ' + ' | '.join([item['method'], str(item['training_seed']),
                            ', '.join(map(str, item['completed_rounds'])), ids, states]) + ' |')
        text.append('')
        datasets.append((dataset, text))

    seeds = list(all_seeds.values())
    complete = sum(all(x[f'R{i}'] is not None for i in range(6)) for x in seeds)
    assert len(selected) == 58 and len(seeds) == 174
    assert complete + len(unfinished) == len(seeds)
    header = ['# Kết quả chính: CUB200/Aircraft 10%, Mammal/Insect-mini 5%', '',
              f"Cập nhật: {combined['checked_at']}", '',
              '- B=100 cho mỗi vòng truy vấn; R0 được ghi riêng.',
              '- Training seed 0/1/2; selection seed R0=17; các bản có T dùng α=0.0.',
              '- Bảng method dùng cost VLM=1/50; cost sweep dùng 1/20, 1/50, 1/100.',
              '- Accuracy (%): trung bình ± độ lệch chuẩn tổng thể trên các seed đã có kết quả.',
              '- Ô không ghi n có đủ 3 seed; ô có n=1 hoặc n=2 là kết quả tạm thời; — là chưa có kết quả.',
              '- CUB200 R0=10% dùng bộ 3 ảnh/full class đã được đối chiếu tương đương trong báo cáo nguồn.', '',
              f'Các run đã có trong bộ theo dõi: **{complete}/{len(seeds)} hoàn thành R0–R5**, '
              f'**{len(unfinished)} chưa hoàn thành**.', '',
              '**Còn thiếu VF+VW có/không T ở Aircraft, Mammal và Insect-mini trong setting mới.** '
              'Các ô này để trống, không thay bằng kết quả setting cũ.', '']
    document = list(header)
    for dataset, lines in datasets:
        document += lines
        own_seeds = [x for x in seeds if x['dataset'] == dataset]
        own_complete = sum(all(x[f'R{i}'] is not None for i in range(6)) for x in own_seeds)
        title = next(title for name, title, _ in SCOPE if name == dataset)
        pct = next(pct for name, _, pct in SCOPE if name == dataset)
        own_header = [f'# {title} — R0={pct}%', '', header[2], ''] + header[4:10]
        own_header += ['', f'Các run đã có: **{own_complete}/{len(own_seeds)} hoàn thành R0–R5**.', '']
        if any(x['dataset'] == dataset for x in missing):
            own_header += ['**Chưa có VF+VW có/không T ở đúng setting này.**', '']
        (OUTPUT / f'{dataset}_results.md').write_text('\n'.join(own_header + lines[2:]) + '\n')
    (OUTPUT / 'summary.md').write_text('\n'.join(document) + '\n')
    summary_fields = ['dataset', 'R0_percent', 'section', 'display_method', 'method',
                      'transition', 'alpha', 'VLM_cost_denominator']
    summary_fields += [f'R{i}_{suffix}' for i in range(6)
                       for suffix in ('mean', 'std_population', 'n', 'seeds')]
    write_csv(OUTPUT / 'summary.csv', list(selected.values()), summary_fields)
    seed_fields = ['dataset', 'R0_percent', 'section', 'method', 'transition', 'alpha',
                   'VLM_cost_denominator', 'training_seed', 'account', 'path']
    seed_fields += [f'R{i}' for i in range(6)]
    write_csv(OUTPUT / 'per_seed.csv', seeds, seed_fields)
    status = dict(checked_at=combined['checked_at'], budget=100,
                  scope=[dict(dataset=d, R0_percent=p) for d, _, p in SCOPE],
                  observed_configurations=len(selected), observed_seed_runs=len(seeds),
                  completed_seed_runs=complete, incomplete_seed_runs=len(unfinished),
                  missing_configurations=missing, incomplete=unfinished)
    (OUTPUT / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps({k: status[k] for k in ('checked_at', 'observed_configurations',
          'observed_seed_runs', 'completed_seed_runs', 'incomplete_seed_runs')}, indent=2))
    print('SAVED', OUTPUT.resolve())


if __name__ == '__main__':
    main()
