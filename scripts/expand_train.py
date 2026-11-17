#!/usr/bin/env python3
import subprocess
from pathlib import Path
OUT = Path('Results/train_gmma_expand.log')
OUT.parent.mkdir(exist_ok=True)
OUT.write_text('')

files = sorted(Path('MarketData/market_data_v4').glob('*_market.parquet'))
summary = []

for f in files:
    try:
        # ask train_gmma to report resampled daily length
        cmd_info = ['conda', 'run', '-n', 'altseason', 'python', 'altseason/train_gmma.py', '--data', str(f), '--info-only']
        res = subprocess.run(cmd_info, capture_output=True, text=True)
        if res.returncode != 0:
            OUT.write_text(OUT.read_text() + f"ERROR info {f}: {res.stderr}\n")
            summary.append((f.name, 0, 'ERROR'))
            continue
        n = int(res.stdout.strip()) if res.stdout.strip() else 0

        horizons = []
        if n >= 90:
            horizons.append(3)
        if n >= 180:
            horizons.append(6)
        if n >= 270:
            horizons.append(9)
        if n >= 360:
            horizons.append(12)
        if n >= 540:
            horizons.append(18)

        if not horizons:
            summary.append((f.name, n, '-'))
            print('Skipping', f.name, 'days', n)
            continue

        hs = ','.join(map(str, horizons))
        OUT.write_text(OUT.read_text() + f"=== {f} ===\nDetected days={n}, training horizons={hs}\n")
        print('Running', f.name, 'horizons', hs)
        cmd = ['conda', 'run', '-n', 'altseason', 'python', 'altseason/train_gmma.py', '--data', str(f), '--horizons', hs, '--min-samples', '100']
        with OUT.open('a') as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=fh)
        summary.append((f.name, n, hs, proc.returncode))
    except Exception as e:
        OUT.write_text(OUT.read_text() + f"ERROR {f}: {e}\n")
        summary.append((f.name, 0, 'ERROR'))

print('\nSummary:')
for s in summary:
    print(s)
