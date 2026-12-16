"""Time a single pooled or replicate-aware workflow in a fresh process.

Run once per implementation and input to compare like-for-like wall time and peak RSS.
"""

import argparse
import json
import resource
import time
from statistics import median

import anndata as ad
from allos.switch_search import SwitchSearch, pseudobulk_diff_splice

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("h5ad")
parser.add_argument("--group", default="cell_type")
parser.add_argument("--replicate", help="Run paired edgePython using this observation column")
parser.add_argument("--layer")
parser.add_argument("--min-reads", type=int)
parser.add_argument("--support", choices=["both", "either"], default="either")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--jobs", type=int, default=1)
parser.add_argument("--save")
args = parser.parse_args()
adata = ad.read_h5ad(args.h5ad)
times = []
for _ in range(args.repeats + 1):
    start = time.perf_counter()
    kw = dict(return_all=True, n_jobs=args.jobs)
    if args.min_reads is not None:
        kw["min_reads"] = args.min_reads
    if args.replicate:
        result = pseudobulk_diff_splice(
            adata,
            primary_col=args.group,
            replicate_col=args.replicate,
            paired=True,
            count_layer=args.layer,
            verbose=False,
            **kw,
        )
    else:
        screen = SwitchSearch(adata, group_columns=args.group, count_layer=args.layer)
        result = screen.find_switches_chi2(support=args.support, **kw)
    times.append(time.perf_counter() - start)
print(
    json.dumps(
        dict(
            shape=adata.shape,
            first_seconds=times[0],
            median_warm_seconds=median(times[1:]),
            max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            rows=len(result),
            gene_fdr_hits=int(result.significant.sum()),
            parameters=vars(args),
        ),
        indent=2,
    )
)
if args.save:
    result.to_csv(args.save, index=False)
