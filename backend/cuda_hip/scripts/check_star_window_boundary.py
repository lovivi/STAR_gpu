#!/usr/bin/env python3
"""Replay SRR31868843.4140611 (RNA mate only) on the GRCh38 v47 SJ149 index."""
import argparse
import os
from pathlib import Path
import re
import subprocess


def records(path):
    rows = []
    with path.open() as sam:
        for line in sam:
            if line.startswith('@'):
                continue
            f = line.rstrip().split('\t')
            tags = {t[:2]: t[5:] for t in f[11:]}
            rows.append((f[0], int(f[1]) & ~256, f[2], int(f[3]), f[4], f[5],
                         *f[6:11], *(int(tags[k]) for k in ('NH', 'AS', 'NM'))))
    return sorted(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fastq', type=Path, help='one RNA read in FASTQ format')
    p.add_argument('output', type=Path, help='new directory for logs and SAMs')
    p.add_argument('--index', type=Path, default=Path('grch38/idx'))
    p.add_argument('--cpu', type=Path, default=Path('STAR_cpu'))
    p.add_argument('--gpu', type=Path, default=Path('STAR_cuda_solo_0diff'))
    args = p.parse_args()
    if args.fastq.read_text().splitlines()[0].split()[0] != '@SRR31868843.4140611':
        p.error('expected SRR31868843.4140611')
    args.output.mkdir()
    for flank in (None, 7, 8):
        label = str(flank or 'default')
        common = ['--runThreadN', '16', '--genomeDir', str(args.index.resolve()),
                  '--readFilesIn', str(args.fastq.resolve()), '--outSAMtype', 'SAM',
                  '--outSAMattributes', 'NH', 'HI', 'AS', 'nM', 'NM', 'MD']
        if flank is not None:
            common.extend(['--winFlankNbins', str(flank)])
        results = []
        for name, binary in [('cpu', args.cpu), ('gpu', args.gpu)]:
            out = args.output / (label + '-' + name)
            out.mkdir()
            cmd = [str(binary.resolve()), *common, '--outFileNamePrefix', str(out.resolve()) + '/']
            if name == 'gpu':
                cmd.extend(['--useMetal', 'Yes'])
            with (out / 'stdout').open('w') as stdout, (out / 'stderr').open('w') as stderr:
                subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr,
                               env=dict(os.environ, GPUBIO_CUDA_TIER='full', GPUBIO_SKIP_FREEGEN='1'))
            if name == 'gpu':
                log = (out / 'Log.out').read_text()
                match = re.search(r'\b1 GPU quer(?:y|ies)\b.*', log)
                if not match:
                    raise RuntimeError(f'{label}: missing GPU query evidence')
                print(label, match.group(), flush=True)
            results.append(records(out / 'Aligned.out.sam'))
        expected = [('chr9', 22999581, '150M', 1, 142, 3)] if flank == 8 else [
            ('chr1', 236978336, '130M20S', 2, 124, 2), ('chr21', 17911133, '136M14S', 2, 124, 5)]
        actual = [(r[2], r[3], r[5], *r[-3:]) for r in results[0]]
        if actual != expected or results[0] != results[1]:
            raise RuntimeError(f'{label}: check CPU fixture and GPU comparison in {args.output}')
        print(label, 'PASS', actual, flush=True)


if __name__ == '__main__':
    main()
