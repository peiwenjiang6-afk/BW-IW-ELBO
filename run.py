"""BW-IW-ELBO synthetic example and Census terminal runs."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
from pathlib import Path
import platform
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from bw_iw_elbo import draw_samples, logistic_estimate, update
from evaluation import evaluate, laplace_reference


def save_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def synthetic_data():
    rng = np.random.RandomState(2025)
    X = np.column_stack([np.ones(1000), rng.normal(size=(1000, 2))])
    probability = 1/(1+np.exp(-(X @ np.array([1.04, .61, -1.25]))))
    y = rng.binomial(1, probability)
    return torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "census"], default="synthetic")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dimension", type=int, choices=[9, 96], default=9)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--updates", type=int)
    parser.add_argument("--step-size", type=float)
    parser.add_argument("--K", type=int)
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    census = args.dataset == "census"
    horizon = args.updates if args.updates is not None else (1000 if census else 200)
    eta = args.step_size if args.step_size is not None else (.001 if census else .1)
    K = args.K if args.K is not None else (5 if census else 10)
    if horizon < 1 or eta <= 0 or K < 1 or args.groups < 1:
        parser.error("updates, step-size, K and groups must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be distinct nonnegative integers")
    if 10000 % K or 10000 < 2*K:
        parser.error("K must divide the 10,000-draw evaluation budget and be at most 5,000")
    if census and args.data_dir is None:
        parser.error("Census requires --data-dir with the six prepared CSV files")
    if args.output.exists():
        parser.error("Output already exists; choose a fresh --output folder")
    if args.data_dir is not None and (args.output.resolve() == args.data_dir.resolve()
                                     or args.data_dir.resolve() in args.output.resolve().parents):
        parser.error("Save results outside the data directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if census:
            from census_data import load_census
            X, y, metadata = load_census(args.data_dir, args.dimension)
            if not metadata["matches_paper_design"]:
                raise ValueError("Prepared data do not match the paper's Census design hash")
        else:
            X, y = synthetic_data()
            metadata = dict(observations=len(y), dimension=X.shape[1], data_seed=2025)
        reference = laplace_reference(X, y)
        args.output.mkdir(parents=True, exist_ok=False)
        config = dict(dataset=args.dataset, data=metadata, seeds=args.seeds, updates=horizon,
                      step_size=eta, K=K, groups=args.groups, chunk_groups=5,
                      H_bounds=[.1, 1.5], prior_variance=10, initial_covariance_scale=5,
                      dtype="float64", device="CPU", threads=1, selection="terminal",
                      evaluation_draws=10000, evaluation_seed="940001+training seed",
                      python=platform.python_version(), torch=torch.__version__,
                      numpy=np.__version__)
        (args.output/"config.json").write_text(json.dumps(config, indent=2)+"\n")
        endpoints, statuses = [], []
        for seed in args.seeds:
            generator = torch.Generator().manual_seed(seed)
            mu = torch.zeros(X.shape[1], dtype=torch.float64)
            cov = 5*torch.eye(X.shape[1], dtype=torch.float64)
            history, completed = [], 0
            status = dict(seed=seed, status="RUNNING", completed_updates=0)
            try:
                for iteration in range(1, horizon+1):
                    eps = draw_samples(args.groups, K, len(mu), generator)
                    a, S, diagnostic = logistic_estimate(X, y, mu, cov, eps)
                    mu, cov, safeguard = update(mu, cov, a, S, eta)
                    completed = iteration
                    history.append(dict(update=iteration, objective_at_update=iteration-1,
                                        **diagnostic, **safeguard))
                    if iteration % 100 == 0 or iteration == horizon:
                        print(f"seed={seed}: {iteration}/{horizon}", flush=True)
                metrics = evaluate(X, y, mu, cov, K=K, seed=940001+seed, reference=reference)
                clips = sum(row["H_clipped"] for row in history)
                endpoints.append(dict(seed=seed, updates=horizon, **metrics,
                                      H_clip_count=clips, H_clip_rate=clips/horizon))
                torch.save(dict(mean=mu, covariance=cov, seed=seed, updates=horizon,
                                training_rng_state=generator.get_state()),
                           args.output/f"posterior_seed{seed}.pt")
                status["status"] = "COMPLETED"
                print(json.dumps(endpoints[-1]), flush=True)
            except KeyboardInterrupt:
                status.update(status="INTERRUPTED", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                status.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                status["completed_updates"] = completed
                statuses.append(status)
                save_csv(args.output/f"history_seed{seed}.csv", history)
                save_csv(args.output/"endpoints.csv", endpoints)
                (args.output/"status.json").write_text(json.dumps(statuses, indent=2)+"\n")
        if any(status["status"] != "COMPLETED" for status in statuses):
            raise SystemExit("A run failed; inspect status.json. Failed runs are not replaced.")


if __name__ == "__main__":
    main()
