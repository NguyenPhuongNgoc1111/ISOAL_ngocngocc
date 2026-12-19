"""Export all observed Mammal/Insect training results without changing jobs."""
from collections import defaultdict
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import re
import statistics


SRC = Path(__file__).resolve().parents[1]
OUT = SRC / 'result/graph/summary/latest_training'
CONVENTIONAL = dict(random='Random', least_confidence='MaxConf', margin='Margin',
                    entropy='Entropy', coreset='Coreset', badge='BADGE', albl='ALBL')
ORDER = ['Random', 'MaxConf', 'Margin', 'Entropy', 'Coreset', 'BADGE', 'ALBL',
         'ISOAL', 'ICIP', 'VF+VW', 'Ours']


def describe(record):
    path = record['path']
    parts = Path(path).parts
    dataset = next((x for x in ('mammal', 'insect_mini') if x in parts), None)
    if dataset is None:
        return None
    budget = int(parts[1].removeprefix('B_'))
    family = next((x for x in ('Conventional', 'ISOAL', 'Human_full_VLM_weak',
                              'VLM_full_VLM_weak', 'Ours') if x in parts), None)
    if family is None:
        raise ValueError(path)
    seed = re.search(r'/seed(\d+)/round_metrics.csv$', path)
    assert seed, path
    if family == 'Conventional':
        method = CONVENTIONAL[parts[parts.index(family) + 1]]
    else:
        method = {'Human_full_VLM_weak': 'ICIP', 'VLM_full_VLM_weak': 'VF+VW'}.get(family, family)
    cost = re.search(r'/cost_1_(\d+)/', path)
    fraction = re.search(r'/round0_fraction_0p(\d+)_seed17/', path)
    alpha = re.search(r'/alpha_(\d+)_(\d+)/', path)
    current = '/validation_5pct_seed42/' in path
    oracle = '/oracle_T_round0_seed' in path
    selection_seed = 42 if 'round0_seed42' in path or 'round0_T_seed42' in path else 17
    transition = 'oracle' if oracle else ('none' if '/w_o_T/' in path or family in ('Conventional', 'ISOAL') else 'R0')
    percent = int(fraction[1]) if fraction else None
    if current:
        section = 'current_R0_%dpct' % percent
    elif fraction:
        section = 'legacy_R0_%dpct' % percent
    elif '/diagnostics/' in path:
        section = 'diagnostic_R0_seed%d' % selection_seed
    else:
        section = 'legacy_B%d' % budget
    return dict(dataset=dataset, budget=budget, section=section, method=method,
                validation='5%/full class' if current else '2 images/full class',
                R0_percent=percent, R0_selection_seed=selection_seed,
                R0_rule=('%d%%/full class' % percent) if fraction else '3 images/full class',
                transition=transition, alpha=(float(alpha[1] + '.' + alpha[2]) if alpha else
                                             (0.0 if transition != 'none' else None)),
                VLM_cost_denominator=int(cost[1]) if cost else None,
                training_seed=int(seed[1]))


META = ['dataset', 'budget', 'section', 'validation', 'R0_rule', 'R0_percent',
        'R0_selection_seed', 'method', 'transition', 'alpha', 'VLM_cost_denominator']


def label(row):
    name = row['method']
    if name not in CONVENTIONAL.values() and name != 'ISOAL':
        if row['transition'] == 'none':
            name += ' w/o T'
        elif row['transition'] == 'oracle':
            name += ' + T_oracle'
        else:
            name += ' + T_R0'
        if row['transition'] != 'none':
            name += ', α=%g' % row['alpha']
        if row['VLM_cost_denominator']:
            name += ', c=1/%d' % row['VLM_cost_denominator']
    return name


def rank(row):
    return (ORDER.index(row['method']), row['VLM_cost_denominator'] != 50,
            row['VLM_cost_denominator'] or 0, row['transition'] != 'none',
            row['transition'] == 'oracle', row['alpha'] or 0)


def format_cell(row, round_id, with_std=False):
    prefix = 'R%d_' % round_id
    value = row[prefix + 'mean']
    if value is None:
        return '–'
    value = '%.2f' % value
    if with_std:
        value += ' ± %.2f' % row[prefix + 'std_population']
    return value + ' (%d)' % row[prefix + 'n']


def section_title(section):
    if section.startswith('current_'):
        return 'B=100 · validation 5%/class · ' + section.removeprefix('current_').replace('_', ' ')
    if section.startswith('legacy_R0_'):
        return 'Pilot cũ · validation 2 ảnh/class · ' + section.removeprefix('legacy_').replace('_', ' ')
    if section.startswith('diagnostic_'):
        return 'Chẩn đoán T · B=100 · validation 2 ảnh/class · ' + section.removeprefix('diagnostic_').replace('_', ' ')
    return section.replace('legacy_B', 'Setting cũ · B=') + ' · R0=3 ảnh/class · validation 2 ảnh/class'


def section_rank(section):
    if section.startswith('current_'):
        return (0, int(re.search(r'(\d+)pct', section)[1]))
    if section.startswith('legacy_B'):
        return (1, int(section.removeprefix('legacy_B')))
    if section.startswith('diagnostic_'):
        return (2, section)
    return (3, section)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_page(dataset, rows, per_seed, checked_at):
    title = 'Mammal' if dataset == 'mammal' else 'Insect-mini'
    chunks = [f'<!doctype html><html lang="vi"><meta charset="utf-8"><title>{title}: toàn bộ kết quả</title>',
              '''<style>body{font:15px system-ui;margin:28px;color:#182230;background:#f7f9fc}h1{margin-bottom:8px}p{max-width:1100px;line-height:1.6}nav{display:flex;gap:15px;flex-wrap:wrap}section{background:white;border:1px solid #dce2ea;border-radius:10px;padding:18px;margin:24px 0;overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #e8edf3;white-space:nowrap;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf2f8;position:sticky;top:0}tr:hover{background:#f5f9ff}.sub{color:#596579;font-size:13px}summary{cursor:pointer;padding:10px 0}input{padding:10px;width:420px;max-width:90%}.tag{background:#eef2f8;padding:4px 7px;border-radius:4px}a{color:#1e5cb3}code{font-size:11px}details{margin-top:14px}@media print{input{display:none}section{break-inside:avoid}body{margin:0;background:white}}</style>''',
              f'<h1>{title}: toàn bộ kết quả train</h1><p>Cập nhật: {html.escape(checked_at)} (JST). ',
              'Mỗi ô là test accuracy (%) <b>mean ± std (n)</b>; std dùng ddof=0, n là số seed có kết quả tại đúng round đó. ',
              'Không cộng hai bản sao Bise/Uchida thành hai seed. “–” là chưa có kết quả. ',
              'Các setting cũ, budget khác, R0 khác và validation khác được tách riêng.</p>',
              '<p>ICIP = Human-Full + VLM-Weak; VF+VW = VLM-Full + VLM-Weak. ',
              'c là giá một nhãn VLM theo đơn vị Human-Full=1. B là budget mỗi vòng query, không gồm R0. ',
              'Phần thiết lập mới dùng α=0.0, R0 selection seed 17, validation split seed 42.</p>',
              '<nav><a href="mammal_all_results_latest.html">Mammal</a><a href="insect_mini_all_results_latest.html">Insect-mini</a>',
              f'<a href="{dataset}_all_results_latest.csv">CSV tổng hợp</a><a href="{dataset}_all_results_per_seed_latest.csv">CSV từng seed</a></nav>',
              '<p><input id="filter" placeholder="Lọc method hoặc setting…"></p>']
    by_section = defaultdict(list)
    for row in rows:
        by_section[row['section']].append(row)
    for section in sorted(by_section, key=section_rank):
        items = sorted(by_section[section], key=rank)
        chunks.append('<section><h2>' + html.escape(section_title(section)) + '</h2>')
        chunks.append('<table><thead><tr><th>Method</th>' + ''.join('<th>R%d</th>' % i for i in range(6)) + '<th>Seed có R5</th><th>RUN / QUE</th></tr></thead><tbody>')
        for row in items:
            chunks.append('<tr><td>' + html.escape(label(row)) + '</td>' +
                          ''.join('<td>' + format_cell(row, i, True) + '</td>' for i in range(6)) +
                          '<td>%d</td><td>%d / %d</td></tr>' % (row['R5_n'], row['RUN'], row['QUE']))
        chunks.append('</tbody></table>')
        chunks.append('<details><summary>Kết quả từng seed và đường dẫn nguồn</summary><table><thead><tr><th>Method / seed</th>' + ''.join('<th>R%d</th>' % i for i in range(6)) + '<th>Nguồn</th></tr></thead><tbody>')
        raw = [x for x in per_seed if x['section'] == section]
        for row in sorted(raw, key=lambda x: (rank(x), x['training_seed'])):
            chunks.append('<tr><td>' + html.escape(label(row)) + ' · seed%d</td>' % row['training_seed'] +
                          ''.join('<td>%s</td>' % ('–' if row['R%d' % i] is None else '%.2f' % row['R%d' % i]) for i in range(6)) +
                          '<td><code>' + html.escape(row['account'] + ':' + row['path']) + '</code></td></tr>')
        chunks.append('</tbody></table></details></section>')
    chunks.append('''<script>document.querySelector('#filter').addEventListener('input',e=>{let q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>{let group=s.querySelector('h2').textContent.toLowerCase();s.querySelectorAll('tbody tr').forEach(r=>{r.hidden=!(r.textContent.toLowerCase().includes(q)||group.includes(q))})})});</script></html>''')
    return ''.join(chunks)


def main():
    source = json.loads((SRC / 'result/open_vlm/control/all_results_latest.json').read_text())
    current = json.loads((OUT / 'postmaintenance_results_latest.json').read_text())
    assert current['checked_at'] == source['checked_at'], 'Refresh both source files first.'
    # Include planned runs with no metrics so queued configurations remain visible.
    records = {(x['account'], x['path']): x for x in source['training']}
    records.update({(x['account'], x['path']): x for x in current['runs']})
    selected = {}
    for record in records.values():
        meta = describe(record)
        if meta is None:
            continue
        key = tuple(meta[k] for k in META) + (meta['training_seed'],)
        score = lambda r: (len({int(x['round']) for x in r['rows']}),
                           bool(r.get('completion_audit')), r['account'] == 'genkai-uchida',
                           r.get('updated_at') or '')
        if key not in selected or score(record) > score(selected[key]):
            selected[key] = dict(record, **meta)
    buckets = defaultdict(list)
    per_seed = []
    for key, record in selected.items():
        scores = {int(x['round']): float(x['test_accuracy']) for x in record['rows']}
        assert len(scores) == len(record['rows']), record['path']
        assert all(0 <= x <= 100 for x in scores.values()), record['path']
        buckets[key[:-1]].append(record)
        row = {k: record[k] for k in META + ['training_seed', 'account', 'path']}
        row['updated_at'] = record.get('updated_at')
        for round_id in range(6):
            row['R%d' % round_id] = scores.get(round_id)
        per_seed.append(row)
    summaries = []
    for key, runs in buckets.items():
        row = dict(zip(META, key))
        for round_id in range(6):
            values = {r['training_seed']: float(x['test_accuracy']) for r in runs for x in r['rows'] if int(x['round']) == round_id}
            prefix = 'R%d_' % round_id
            row[prefix + 'mean'] = statistics.mean(values.values()) if values else None
            row[prefix + 'std_population'] = statistics.pstdev(values.values()) if values else None
            row[prefix + 'n'] = len(values)
            row[prefix + 'seeds'] = ' '.join(map(str, sorted(values)))
        row['RUN'] = sum(any(j['state'] == 'RUN' for j in r.get('active_jobs', [])) for r in runs)
        row['QUE'] = sum(any(j['state'] == 'QUE' for j in r.get('active_jobs', [])) for r in runs)
        summaries.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(checked_at=source['checked_at'], scheduler_counts=current['scheduler_counts'],
                  definition='test_accuracy percent; mean of distinct available training seeds per round; population std (ddof=0)',
                  unique_runs=len(selected), configuration_count=len(summaries),
                  summary=summaries, per_seed=per_seed)
    (OUT / 'mammal_insect_all_results_latest.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for dataset in ('mammal', 'insect_mini'):
        rows = [r for r in summaries if r['dataset'] == dataset]
        seeds = [r for r in per_seed if r['dataset'] == dataset]
        write_csv(OUT / (dataset + '_all_results_latest.csv'), rows)
        write_csv(OUT / (dataset + '_all_results_per_seed_latest.csv'), seeds)
        (OUT / (dataset + '_all_results_latest.html')).write_text(build_page(dataset, rows, seeds, source['checked_at']))
        print(dataset, 'configurations', len(rows), 'unique training seeds/runs', len(seeds))
        for section in sorted({r['section'] for r in rows}, key=section_rank):
            print('\n' + section_title(section))
            for row in sorted((r for r in rows if r['section'] == section), key=rank):
                print(label(row), '|', ' | '.join(format_cell(row, i) for i in range(6)), '| R/Q', row['RUN'], row['QUE'])
    print('CHECKED', source['checked_at'])
    print('REPORTS', OUT)


if __name__ == '__main__':
    main()
