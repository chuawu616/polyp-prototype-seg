"""Turn the JSON outputs of the verification scripts into CSV tables (docs/results/verification/*.csv).

  python tools/verification/export_tables.py docs/results/verification
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402

DS = ['CVC-ClinicDB', 'Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'{path}: {len(rows)} rows')


def original_log_scores(run):
    """The per-dataset Dice that the original training log printed for this checkpoint's epoch.

    docs/results/reevaluation.csv stores 4 decimals, so a comparison with it is bounded by rounding (5e-5); the
    original logs (archive/train_logs) print the legacy-protocol Dice of every epoch at full precision. Returns
    (log epoch, {dataset: Dice}), or ('', '') for a checkpoint without a verified log (or without archive/train_logs)."""
    from tools.parse_logs import parse  # noqa: E402
    row = REF[run]
    path = os.path.join('archive/train_logs', row['log'])
    if row['verified'] != 'True' or not row['log'] or not os.path.exists(path):
        return '', ''
    runs = parse(path)
    return row['log_epoch'], runs[int(row['log_run']) - 1]['epochs'][int(row['log_epoch'])]


def reevaluation(out):
    global REF
    REF = {r['checkpoint']: r for r in csv.DictReader(open('docs/results/reevaluation.csv'))}
    rows = []
    for f in sorted(glob.glob(os.path.join(out, 'reevaluation_local', '*.json'))):
        d = json.load(open(f))
        epoch, logged = original_log_scores(d["run"])
        diff_log = '' if not logged else f"{max(abs(d['legacy'][ds]['dice'] - logged[ds]) for ds in DS):.1e}"
        rows.append([d['name'], d['run'], f"{d['unified_mDice']:.4f}", f"{d['ref_unified_mDice']:.4f}",
                     f"{d['max_abs_diff_unified']:.1e}", d['legacy_protocol'], f"{d['legacy_mDice']:.4f}",
                     '' if d['ref_legacy_mDice'] is None else f"{d['ref_legacy_mDice']:.4f}", epoch, diff_log]
                    + [f"{d['unified'][ds]['dice']:.4f}" for ds in DS])
    if rows:
        write(os.path.join(out, 'reevaluation_local.csv'),
              ['checkpoint', 'original_run', 'unified_mDice_local', 'unified_mDice_server',
               'max_abs_diff_per_dataset_vs_server_4dp', 'legacy_protocol', 'legacy_mDice_local', 'legacy_mDice_server',
               'original_log_epoch', 'max_abs_diff_legacy_vs_original_log']
              + [f'{ds}_local' for ds in DS], rows)


def geometry(path, csv_path):
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    rows = []
    for name, r in d.items():
        rows.append([name] + [f"{r[c][k]:.3f}" if k in r[c] else '' for c in ('FG', 'BG')
                              for k in ('row', 'col', 'dist', 'colour')]
                    + [' '.join(f'{x:.2f}' for x in r['FG']['share']), ' '.join(f'{x:.2f}' for x in r['BG']['share'])])
    write(csv_path, ['model', 'FG_eta2_row', 'FG_eta2_col', 'FG_eta2_boundary_dist', 'FG_eta2_colour',
                     'BG_eta2_row', 'BG_eta2_col', 'BG_eta2_boundary_dist', 'BG_eta2_colour',
                     'FG_usage', 'BG_usage'], rows)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'docs/results/verification'
    reevaluation(out)
    geometry(os.path.join(out, 'subclass_geometry.json'), os.path.join(out, 'subclass_geometry.csv'))
    geometry(os.path.join(out, 'followup_geometry.json'), os.path.join(out, 'followup_geometry.csv'))


if __name__ == '__main__':
    main()
