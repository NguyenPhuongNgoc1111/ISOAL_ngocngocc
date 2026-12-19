"""Submit the twelve matched Mammal/Insect R0=5% Ours cost-sweep jobs on Bise."""
import collections
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/ours_mammal_insect_5pct_cost20_100_seed012_bbatch4gpu60h_20261204'
RESOURCES = dict(queue='b-batch', node=1, gpus=4, main_training_gpus=1, elapse='60:00:00')


def now():
    return datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix('.atomic_tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def native_env():
    return {k: v for k, v in os.environ.items()
            if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE')}


def queue():
    result = subprocess.run(['pjstat', '-v'], env=native_env(), capture_output=True,
                            text=True, check=True, timeout=40)
    jobs = {}
    for line in result.stdout.splitlines():
        words = line.split()
        if len(words) > 3 and words[0].isdigit():
            jobs[words[0]] = dict(name=words[1], state=words[3], line=line)
    return jobs


def main():
    authorization = json.loads((CONTROL / 'submission_authorization.json').read_text())
    assert authorization['action'] == 'submit' and authorization['account'] == 'genkai-bise'
    assert authorization['job_count'] == 12 and authorization['resources'] == RESOURCES
    assert sha(CONTROL / 'preparation_before_submission.json') == authorization['approved_preparation_sha256']
    assert sha(CONTROL / 'review_before_submission.json') == authorization['approved_review_sha256']
    approved = json.loads((CONTROL / 'preparation_before_submission.json').read_text())
    record = json.loads((CONTROL / 'submission_receipt.json').read_text())
    review = json.loads((CONTROL / 'review_summary.json').read_text())
    assert record['jobs'] == approved['jobs'] and record['resources'] == RESOURCES
    assert review['status'] == 'PASS' and review['job_count'] == 12 and review['actual_query_cost_tests'] == 2
    assert review['round_checkpoint_and_RNG_resume_tested']
    audit = json.loads((CONTROL / 'cpu_integration_audit.json').read_text())
    assert audit['status'] == 'PASS' and audit['cli_checks'] == 12 and audit['negative_setting_changes_rejected'] == 120
    assert 'Ran 2 tests' in (CONTROL / 'cost_tests.log').read_text()
    assert '\nOK' in (CONTROL / 'cost_tests.log').read_text()
    assert json.loads((CONTROL / 'resources.json').read_text()) == RESOURCES
    jobs = record['jobs']
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == len({j['job_name'] for j in jobs}) == 12
    assert {(j['dataset'], j['cost_denominator'], j['training_seed']) for j in jobs} == {
        (dataset, denominator, seed) for dataset in ('mammal', 'insect_mini')
        for denominator in (20, 100) for seed in (0, 1, 2)}
    active = queue()
    for job in jobs:
        assert job['dataset'] in ('mammal', 'insect_mini') and job['percent'] == 5 and job['account'] == 'genkai-bise'
        assert {k: job[k] for k in RESOURCES} == RESOURCES
        assert sha(job['job_path']) == job['job_sha256'] and sha(job['plan_path']) == job['plan_sha256']
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
        plan = json.loads(Path(job['plan_path']).read_text())
        dataset, denominator = job['dataset'], job['cost_denominator']
        assert plan['initial_count'] == {'mammal': 3436, 'insect_mini': 6101}[dataset]
        assert plan['validation_count'] == {'mammal': 3475, 'insect_mini': 6376}[dataset]
        reference = json.loads(Path(plan['source_reference_plan']).read_text())
        assert sha(plan['source_reference_plan']) == plan['source_reference_sha256']
        assert {k for k in job['args'] if job['args'][k] != reference['variants']['w_T']['args'][k]} == {'cost_weak', 'output_dir'}
        for field in ('initial_path', 'initial_sha256', 'split_plan_path', 'matrices', 'core_code_sha256'):
            assert plan[field] == reference[field], field
        assert plan['cost_VLM_weak'] == plan['cost_VLM_full'] == 1. / denominator
        assert plan['enabled_transition_matrices'] == ['weak', 'full']
        assert job['args'] == plan['variants'][job['variant']]['args']
        args = job['args']
        assert args['budget'] == 100 and args['batch_size'] == 32 and args['num_epochs'] == 50
        assert args['num_rounds'] == 6 and args['round0_selection_seed'] == 17
        assert not args['no_ai_full'] and not args['no_vlm_labels'] and not args['no_transition_matrix']
        assert args['cost_weak'] == 1. / denominator and args['cost_human_weak'] == .1
        assert args['transition_matrix_smoothing_alpha'] == 0. and args['transition_matrix_source'] == 'round0'
        assert args['ai_full_to_weak_mode'] == 'none'
        previous = record['submitted_jobs'].get(job['key'])
        if previous:
            assert previous['status'] == 'submitted', 'Reconcile the earlier submission before retrying'
            continue
        assert not any(j['name'] == job['job_name'] for j in active.values()), 'Matching active job exists'
        output = Path(job['output_dir'])
        assert not output.exists() or not any(output.iterdir()), 'Output already populated'
    save(CONTROL / 'presubmission_verification.json',
         dict(status='PASS', checked_at=now(), job_count=12, all_approved_hashes_match=True,
              scope_and_resources_match=True, duplicate_active_jobs=0))
    print('ALL_TWELVE_APPROVED_PRESUBMISSION_CHECKS_PASS', flush=True)
    record['submission_authorization'] = authorization
    for job in jobs:
        if job['key'] in record['submitted_jobs']:
            continue
        entry = dict(status='submitting', attempted_at=now())
        record['submitted_jobs'][job['key']] = entry
        record['status'] = 'SUBMITTING'
        save(CONTROL / 'submission_receipt.json', record)
        try:
            result = subprocess.run(['pjsub', job['job_path']], env=native_env(),
                                    capture_output=True, text=True, timeout=45)
        except BaseException as exc:
            entry.update(status='needs_reconciliation', error=repr(exc))
            save(CONTROL / 'submission_receipt.json', record)
            raise
        entry.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r'Job\s+(\d+)\s+submitted', result.stdout + '\n' + result.stderr, re.I)
        if result.returncode or not match:
            entry['status'] = 'needs_reconciliation'
            save(CONTROL / 'submission_receipt.json', record)
            raise RuntimeError(entry)
        entry.update(status='submitted', job_id=match.group(1), submitted_at=now())
        record['submitted_count'] = sum(e['status'] == 'submitted' for e in record['submitted_jobs'].values())
        save(CONTROL / 'submission_receipt.json', record)
        print('SUBMITTED', record['submitted_count'], '/12', job['key'], entry['job_id'], flush=True)
    active = queue()
    for job in jobs:
        entry = record['submitted_jobs'][job['key']]
        state = active.get(entry['job_id'])
        assert state and state['name'] == job['job_name'] and state['state'] in ('QUE', 'RUN')
        assert '0060:00:00' in state['line'] and 'b-batch' in state['line']
        entry['scheduler_at_verification'] = state
    assert record['submitted_count'] == 12
    record.update(status='ALL_TWELVE_SUBMITTED_AND_NATIVE_VERIFIED', checked_at=now())
    save(CONTROL / 'submission_receipt.json', record)
    with (CONTROL / 'submitted_jobs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('dataset', 'VLM_cost_denominator', 'seed', 'job_id', 'elapse', 'job_script', 'output_dir'))
        for job in jobs:
            writer.writerow((job['dataset'], job['cost_denominator'], job['training_seed'], record['submitted_jobs'][job['key']]['job_id'],
                             job['elapse'], job['job_path'], job['output_dir']))
    review.update(submission_status=record['status'], submitted_job_count=12,
                  resource_selection_status='USER_APPROVED_60H_SUBMITTED',
                  submission_requires_user_approval=False, submitted_at=record['checked_at'],
                  native_state=dict(collections.Counter(e['scheduler_at_verification']['state']
                                                       for e in record['submitted_jobs'].values())))
    save(CONTROL / 'review_summary.json', review)
    print('ALL_TWELVE_SUBMITTED_AND_NATIVE_VERIFIED', review['native_state'], record['checked_at'], flush=True)


if __name__ == '__main__':
    assert Path.home() == PROJECT.parents[1], 'Submit only under the Bise account'
    with (CONTROL / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
