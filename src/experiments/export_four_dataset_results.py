"""Combine live training metrics and completed archived logs, keeping protocols separate."""
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import re
import statistics

import export_mammal_insect_results as mi

SRC = Path(__file__).resolve().parents[1]
OUT = SRC / 'result/graph/summary/latest_training'
NAMES = dict(cub200='CUB200', aircraft='Aircraft', mammal='Mammal', insect_mini='Insect-mini')
ACCURACY = re.compile(r'test accuracy:\s*([0-9]+(?:\.[0-9]+)?)\s*%')


def describe_extra(record):
    path = record['path']
    parts = Path(path).parts
    if len(parts) < 5 or parts[1] != 'B_100' or parts[2] not in ('cub200', 'aircraft'):
        return None
    dataset, family = parts[2:4]
    seed = int(re.search(r'/seed(\d+)/round_metrics.csv$', path)[1])
    method = mi.CONVENTIONAL[parts[4]] if family == 'Conventional' else {
        'Human_full_VLM_weak': 'ICIP', 'VLM_full_VLM_weak': 'VF+VW'}.get(family, family)
    if method not in mi.ORDER:
        raise ValueError(path)
    fraction = re.search(r'/round0_fraction_0p(\d+)_seed17/', path)
    percent = int(fraction[1]) if fraction else 10
    transition = 'none' if family in ('Conventional', 'ISOAL') or '/w_o_T/' in path else 'R0'
    cost = re.search(r'/cost_1_(\d+)/', path)
    alpha = re.search(r'/alpha_(\d+)_(\d+)/', path)
    return dict(dataset=dataset, budget=100, section='current_R0_%dpct' % percent,
                validation='5%/full class' if dataset == 'aircraft' else '2 images/full class',
                R0_rule=('%d%%/full class' % percent) if fraction else '3 images/full class (600 total)',
                R0_percent=percent, R0_selection_seed=17, method=method, transition=transition,
                alpha=float(alpha[1] + '.' + alpha[2]) if alpha else (0.0 if transition != 'none' else None),
                VLM_cost_denominator=int(cost[1]) if cost else None, training_seed=seed)


def archived_runs():
    source = SRC / 'result/open_vlm/control/all_tables_20261130/cub_aircraft_archived_ablation_and_costs.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for row in rows:
        dataset = row['dataset']
        method = 'ISOAL' if row['method'] == 'ISOAL' else row['method'].split(' + T')[0].split(' w/o T')[0]
        transition = 'none' if row['method'] == 'ISOAL' or 'w/o T' in row['method'] else 'R0'
        percent = 10 if dataset == 'cub200' else None
        denominator = int(row['cost'].split('/')[1]) if method not in ('ISOAL',) else None
        base = dict(dataset=dataset, budget=100,
                    section='current_R0_10pct' if dataset == 'cub200' else 'legacy_B100_3_per_class',
                    validation='2 images/full class', R0_rule='3 images/full class', R0_percent=percent,
                    R0_selection_seed=17, method=method, transition=transition,
                    alpha=float(row['alpha']) if row['alpha'] else None,
                    VLM_cost_denominator=denominator)
        sources = json.loads(row['sources'])
        assert len(sources) == 3
        observed = []
        for relative in sources:
            file = SRC / relative
            values = list(map(float, ACCURACY.findall(file.read_text(errors='replace'))))
            assert len(values) == 6, (file, len(values))
            seed = int(re.search(r'/seed(\d+)/', relative)[1])
            item = dict(base, training_seed=seed, account='archived local log', path=relative,
                        updated_at=None, rows=[dict(round=str(i), test_accuracy=str(v)) for i, v in enumerate(values)],
                        active_jobs=[], completion_audit=None, latest_checkpoint=None,
                        provenance='Completed archived logs; original accuracy is rounded to 2 decimals')
            observed.append(values)
            result.append(item)
        for i in range(6):
            assert abs(statistics.mean(x[i] for x in observed) - float(row[f'R{i}_mean'])) < 1e-8, (row, i)
    return result


def table_label(row):
    name = row['method']
    if name not in mi.CONVENTIONAL.values() and name != 'ISOAL':
        name += ' w/o T' if row['transition'] == 'none' else ' + T'
        if row['transition'] != 'none':
            name += ', α=%g' % row['alpha']
        if row['VLM_cost_denominator']:
            name += ', cost 1/%d' % row['VLM_cost_denominator']
    return name


def render(dataset, rows, checked):
    title = NAMES[dataset]
    notes = ('Validation giữ nguyên 2 ảnh/full class. Nhóm R0=10% dùng kết quả đã hoàn thành với '
             'R0=3 ảnh/full class (600 ảnh), được bảng đối chiếu cũ xác nhận khớp SHA của R0. '
             'Các số từ LOG là accuracy được log gốc làm tròn 2 chữ số.' if dataset == 'cub200' else
             'Setting hiện tại: validation 5%/full class, split seed42. Các kết quả validation 2 ảnh/class cũ nằm ở mục riêng.')
    parts = [f'<!doctype html><html lang="vi"><meta charset="utf-8"><title>{title}: toàn bộ kết quả</title>',
             '<style>body{font:15px system-ui;margin:26px;color:#182230;background:#f7f9fc}section{background:white;border:1px solid #dce2ea;border-radius:8px;padding:16px;margin:22px 0;overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #e5e9ee;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf2f8}p{line-height:1.6;max-width:1100px}a{color:#1e5cb3}nav{display:flex;gap:18px;flex-wrap:wrap}</style>',
             f'<h1>{title}: toàn bộ kết quả train</h1><p>Cập nhật nguồn live: {html.escape(checked)} JST. {notes}</p>',
             '<p>Mỗi ô: mean ± std (n), accuracy (%); std dùng ddof=0, n là số training seed có kết quả tại round đó. '
             'Chỉ giữ một bản Bise/Uchida cho mỗi cấu hình và seed. Không trộn các validation, budget, R0 hay α khác nhau. '
             'ICIP = Human-Full + VLM-Weak; VF+VW = VLM-Full + VLM-Weak.</p><nav>']
    parts += [f'<a href="{d}_all_results_latest.html">{name}</a>' for d, name in NAMES.items()]
    parts += [f'<a href="{dataset}_all_results_latest.csv">CSV tổng hợp</a>',
              f'<a href="{dataset}_all_results_per_seed_latest.csv">CSV từng seed và nguồn</a></nav>']
    sections = sorted({r['section'] for r in rows}, key=lambda s: (s.startswith('legacy'), s))
    for section in sections:
        items = sorted([r for r in rows if r['section'] == section], key=mi.rank)
        first = items[0]
        r0 = 'R0=3 ảnh/full class (nhóm 10%)' if dataset == 'cub200' and first['R0_percent'] == 10 else 'R0=' + first['R0_rule']
        heading = f"B={first['budget']} · {r0} · validation {first['validation']}"
        parts.append('<section><h2>' + html.escape(heading) + '</h2><table><thead><tr><th>Method</th>' +
                     ''.join('<th>R%d</th>' % i for i in range(6)) + '<th>RUN / QUE</th></tr></thead><tbody>')
        for row in items:
            parts.append('<tr><td>' + html.escape(table_label(row)) + '</td>' +
                         ''.join('<td>' + mi.format_cell(row, i, True) + '</td>' for i in range(6)) +
                         '<td>%d / %d</td></tr>' % (row['RUN'], row['QUE']))
        parts.append('</tbody></table></section>')
    return ''.join(parts) + '</html>'


def main():
    mi.main()
    combined = json.loads((OUT / 'mammal_insect_all_results_latest.json').read_text())
    source = json.loads((SRC / 'result/open_vlm/control/all_results_latest.json').read_text())
    assert combined['checked_at'] == source['checked_at']
    selected = {}
    for record in source['training']:
        meta = describe_extra(record)
        if meta is None:
            continue
        item = dict(record, **meta, provenance='Live Genkai round_metrics.csv')
        key = tuple(item[k] for k in mi.META if k != 'R0_rule') + (item['training_seed'],)
        score = lambda r: (len(r['rows']), bool(r.get('completion_audit')), r['account'] == 'genkai-uchida')
        if key not in selected or score(item) > score(selected[key]):
            selected[key] = item
    for item in archived_runs():
        key = tuple(item[k] for k in mi.META if k != 'R0_rule') + (item['training_seed'],)
        assert key not in selected, 'Archived and live data overlap; reconcile explicitly'
        selected[key] = item
    buckets = defaultdict(list)
    per_seed = []
    for key, record in selected.items():
        buckets[key[:-1]].append(record)
        row = {k: record[k] for k in mi.META + ['training_seed', 'account', 'path', 'provenance']}
        values = {int(x['round']): float(x['test_accuracy']) for x in record['rows']}
        assert len(values) == len(record['rows']) and all(0 <= v <= 100 for v in values.values())
        for i in range(6):
            row[f'R{i}'] = values.get(i)
        per_seed.append(row)
    summaries = []
    for records in buckets.values():
        row = {k: records[0][k] for k in mi.META}
        for i in range(6):
            values = {r['training_seed']: float(x['test_accuracy']) for r in records for x in r['rows'] if int(x['round']) == i}
            row[f'R{i}_mean'] = statistics.mean(values.values()) if values else None
            row[f'R{i}_std_population'] = statistics.pstdev(values.values()) if values else None
            row[f'R{i}_n'] = len(values)
            row[f'R{i}_seeds'] = ' '.join(map(str, sorted(values)))
        row['RUN'] = sum(any(j['state'] == 'RUN' for j in r.get('active_jobs', [])) for r in records)
        row['QUE'] = sum(any(j['state'] == 'QUE' for j in r.get('active_jobs', [])) for r in records)
        summaries.append(row)
    for dataset in ('cub200', 'aircraft'):
        rows = [r for r in summaries if r['dataset'] == dataset]
        seeds = [r for r in per_seed if r['dataset'] == dataset]
        mi.write_csv(OUT / f'{dataset}_all_results_latest.csv', rows)
        mi.write_csv(OUT / f'{dataset}_all_results_per_seed_latest.csv', seeds)
        (OUT / f'{dataset}_all_results_latest.html').write_text(render(dataset, rows, source['checked_at']))
    combined['summary'] += summaries
    combined['per_seed'] += per_seed
    combined['datasets'] = NAMES
    combined['configuration_count'] = len(combined['summary'])
    combined['unique_runs'] = len(combined['per_seed'])
    combined['CUB200_protocol_note'] = 'Validation 2/full class; historical 600-image R0 retained as the completed 10% group (matching initial-index SHA in the existing fraction report)'
    combined['archived_log_accuracy_precision'] = '2 decimal places, independently recomputed and matched against archived summary CSV'
    (OUT / 'four_datasets_all_results_latest.json').write_text(json.dumps(combined, indent=2, ensure_ascii=False) + '\n')
    mi.write_csv(OUT / 'four_datasets_all_results_latest.csv', combined['summary'])
    index = '<!doctype html><meta charset="utf-8"><title>All training results</title><h1>Toàn bộ kết quả train</h1><p>' + html.escape(source['checked_at']) + ' JST</p><ul>'
    index += ''.join(f'<li><a href="{d}_all_results_latest.html">{name}</a></li>' for d, name in NAMES.items())
    index += '</ul><p><a href="four_datasets_all_results_latest.csv">CSV tổng hợp 4 dataset</a></p>'
    (OUT / 'four_datasets_all_results_latest.html').write_text(index)
    print('FOUR_DATASETS_COMPLETE', combined['configuration_count'], 'configurations', combined['unique_runs'], 'unique runs')


if __name__ == '__main__':
    main()
