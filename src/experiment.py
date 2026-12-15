import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax import Array

from src.config import CollocationConfig, ModelConfig, TrainConfig
from src.metrics import (
    convergence_rate,
    dofs_to_reach,
    max_error,
    n_params,
    rel_l2_error,
)
from src.plotting import plot_loss_bands, plot_solution_grid
from src.sampling import Resampler
from src.train import train

Run = dict[str, Any]
Results = dict[str, list[Run]]

ARRAYS = ("loss_history", "rel_l2_history", "metric_steps", "u")


def compare_models(
    models: Mapping[str, ModelConfig],
    train_cfg: TrainConfig,
    loss: Callable[[nnx.Module], Array],
    predict_fn: Callable[[nnx.Module], Array],
    u_exact: Array,
    out_dir: str | Path,
    title: str,
    *,
    problem: Mapping[str, Any] | None = None,
    collocation: CollocationConfig | None = None,
    resampler: Resampler | None = None,
    wrap: Callable[[nnx.Module], nnx.Module] | None = None,
    metrics_fn: Callable[[nnx.Module], dict[str, float]] | None = None,
    overrides: Mapping[str, TrainConfig] | None = None,
    run_name: str | None = None,
    x: Array | None = None,
    x_label: str = "x",
    y_label: str = "u(x)",
) -> tuple[Results, Path]:
    """Train every model in `models` on the same loss and save the results.

    `collocation` is only recorded, with the settings and in the default run
    name; the points themselves are already inside `loss`. With a `resampler`
    (see src.train.train), `loss` takes the points as its second argument.
    `metrics_fn(model)` returns further errors of the trained model, e.g. the
    H1 errors of src.metrics.rel_h1_errors; they are saved and tabulated.
    """
    if run_name is None:
        tag = collocation.tag if collocation is not None else ""
        run_name = "-".join(filter(None, (train_cfg.name, tag)))
    run_dir = Path(out_dir) / "runs" / run_name
    figs = run_dir / "figs"
    # A rerun replaces the run as a whole: left in place, the files of a model
    # since removed from `models` would be loaded and plotted with the new ones.
    for sub in ("results", "figs", "models"):
        shutil.rmtree(run_dir / sub, ignore_errors=True)
    figs.mkdir(parents=True, exist_ok=True)

    results: Results = {}
    for name, model_cfg in models.items():
        cfg = (overrides or {}).get(name, train_cfg)
        settings = {
            "model": _model_settings(model_cfg),
            "train": asdict(cfg),
            "problem": dict(problem or {}),
            "collocation": None
            if collocation is None
            else {"type": type(collocation).__name__, **asdict(collocation)},
            "wrap": None if wrap is None else wrap.__name__,
        }
        print(f"\n ----- MODEL: {name} -----")
        runs = run_model(
            model_cfg,
            cfg,
            loss,
            predict_fn,
            u_exact,
            wrap,
            resampler,
            metrics_fn,
            save_stem=run_dir / "models" / name,
        )
        _save(run_dir / "results" / name, settings, runs, u_exact, x)
        results[name] = runs

    slug = title.replace(" ", "_")
    marks = stage_switches(results)
    plot_loss_bands(
        {n: _pad([r["loss_history"] for r in runs]) for n, runs in results.items()},
        str(figs / f"{slug}_loss.pdf"),
        f"{title} - loss (median over seeds)",
        marks=marks,
    )
    curves = {n: _common_steps(runs) for n, runs in results.items()}
    plot_loss_bands(
        {n: c for n, (_, c) in curves.items()},
        str(figs / f"{slug}_rel_l2.pdf"),
        f"{title} - relative L2 error (median over seeds)",
        steps={n: s for n, (s, _) in curves.items()},
        y_label="rel. L2 error",
        marks=marks,
    )
    if x is not None:
        plot_solution_grid(
            x,
            u_exact,
            {n: median_prediction(runs) for n, runs in results.items()},
            x_label,
            y_label,
            title,
            str(figs / f"{slug}_solutions.pdf"),
        )

    table = summarize(results)
    print("\n" + table)
    (run_dir / "summary.txt").write_text(table + "\n")
    return results, run_dir


def run_model(
    model_cfg,
    train_cfg,
    loss,
    predict_fn,
    u_exact,
    wrap=None,
    resampler=None,
    metrics_fn=None,
    save_stem=None,
) -> list[Run]:
    """Build and train one model per seed of `train_cfg`.

    `metrics_fn(model)`, if given, is called on each trained model and its
    dict is stored under the run's "metrics" key.
    """
    runs = []
    for seed in train_cfg.seeds:
        print(f"\n ----- seed {seed} -----")
        model = model_cfg.build(nnx.Rngs(seed))
        if wrap is not None:
            model = wrap(model)
        res = train(
            model,
            loss,
            train_cfg,
            metric_fn=lambda m: rel_l2_error(predict_fn(m), u_exact),
            resampler=resampler,
        )
        if save_stem is not None:
            _save_model(_model_path(save_stem, seed), model)
        u = predict_fn(model)
        runs.append(
            {
                "seed": seed,
                "n_params": n_params(model),
                "rel_l2": rel_l2_error(u, u_exact),
                "max_err": max_error(u, u_exact),
                "best_loss": res.best_loss,
                "n_steps": len(res.loss_history),
                "train_time": res.train_time,
                "stage_ends": list(res.stage_ends),
                "stop_reasons": list(res.stop_reasons),
                "loss_history": res.loss_history,
                "rel_l2_history": res.metric_history,
                "metric_steps": res.metric_steps,
                "u": u,
                "metrics": {} if metrics_fn is None else metrics_fn(model),
            }
        )
    return runs


def stage_switches(results: Results) -> dict[str, int] | None:
    """The steps where one stage hands over to the next, for plot_loss_bands.

    Only given when every seed of every model switched at the same steps, as
    with fixed-length stages; with early stopping the switches differ per seed
    and a single line per switch would be misleading, so None is returned.
    """
    ends = {tuple(r["stage_ends"][:-1]) for runs in results.values() for r in runs}
    if len(ends) != 1:
        return None
    return {f"stage {i + 1} end": step for i, step in enumerate(ends.pop())}


def median_prediction(runs: list[Run]) -> Array:
    return jnp.median(jnp.stack([r["u"] for r in runs]), axis=0)


def summarize(results: Results) -> str:
    """Table with one row per model, aggregated over its seeds.

    The std is the sample std (ddof=1): with a handful of seeds the population
    std understates the spread, by a factor sqrt(2/3) for three. One seed gives nan.
    Each entry of a run's "metrics" gets a column of its own, after rel L2.
    """
    first = next(iter(results.values()))[0]
    extra = list(first.get("metrics", {}))
    header = (
        f"{'model':<26}{'params':>8}{'rel L2 (mean +- std)':>24}"
        + "".join(f"{k + ' (mean +- std)':>24}" for k in extra)
        + f"{'best loss':>12}{'steps':>8}{'time [s]':>10}"
    )
    rows = [header, "-" * len(header)]
    for name, runs in results.items():
        rel, best, steps, time = (
            jnp.array([r[k] for r in runs])
            for k in ("rel_l2", "best_loss", "n_steps", "train_time")
        )
        cols = ""
        for k in extra:
            v = jnp.array([r["metrics"][k] for r in runs])
            cols += f"{v.mean():>14.3e} +- {v.std(ddof=1):<7.1e}"
        rows.append(
            f"{name:<26}{runs[0]['n_params']:>8}"
            f"{rel.mean():>14.3e} +- {rel.std(ddof=1):<7.1e}"
            + cols
            + f"{jnp.median(best):>12.3e}{int(jnp.median(steps)):>8}"
            f"{jnp.median(time):>10.1f}"
        )
    return "\n".join(rows)


def load_results(run_dir: str | Path) -> Results:
    """Every model saved in a run folder."""
    return {
        p.stem: _load(p.with_suffix(""))
        for p in sorted((Path(run_dir) / "results").glob("*.json"))
    }


def load_model(
    run_dir: str | Path,
    name: str,
    model_cfg: ModelConfig,
    seed: int = 0,
    wrap: Callable[[nnx.Module], nnx.Module] | None = None,
) -> nnx.Module:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "results" / f"{name}.json").read_text())
    if json.loads(_to_json(_model_settings(model_cfg))) != meta["settings"]["model"]:
        raise ValueError(f"{name} in {run_dir} was trained with other model settings")
    if (None if wrap is None else wrap.__name__) != meta["settings"]["wrap"]:
        raise ValueError(f"{name} in {run_dir} was trained with another wrap")

    model = model_cfg.build(nnx.Rngs(seed))
    if wrap is not None:
        model = wrap(model)
    state = nnx.state(model, nnx.Param)
    with jnp.load(_model_path(run_dir / "models" / name, seed)) as data:
        leaves = jax.tree_util.tree_map_with_path(
            lambda path, _: jnp.asarray(data[jax.tree_util.keystr(path)]), state
        )
    nnx.update(model, leaves)
    return model


# ---------- Saving and loading ----------


def _json_value(obj: Any) -> Any:
    return obj.__name__ if callable(obj) else obj.tolist()


def _to_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=_json_value)


def _model_settings(model_cfg: ModelConfig) -> dict[str, Any]:
    return {"type": type(model_cfg).__name__, **asdict(model_cfg)}


def _model_path(stem: Path, seed: int) -> Path:
    return stem.parent / f"{stem.name}_seed{seed}.npz"


def _save_model(path: Path, model: nnx.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves, _ = jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))
    jnp.savez(path, **{jax.tree_util.keystr(k): v for k, v in leaves})


def _save(stem: Path, settings, runs, u_exact, x) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: _pad([r[k] for r in runs]) for k in ARRAYS}
    if x is not None:
        arrays["x"] = jnp.asarray(x)
    jnp.savez(stem.with_suffix(".npz"), u_exact=jnp.asarray(u_exact), **arrays)
    meta = {
        "settings": settings,
        "runs": [{k: v for k, v in r.items() if k not in ARRAYS} for r in runs],
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": {p: version(p) for p in ("jax", "flax", "optax", "soap-jax")},
        "x64": jax.config.jax_enable_x64,
    }
    stem.with_suffix(".json").write_text(_to_json(meta))


def _load(stem: Path) -> list[Run]:
    """The saved runs of one model."""
    meta = json.loads(stem.with_suffix(".json").read_text())
    with jnp.load(stem.with_suffix(".npz")) as data:
        runs = []
        for i, r in enumerate(meta["runs"]):
            n_checks = int(jnp.sum(~jnp.isnan(data["metric_steps"][i])))
            runs.append(
                {
                    **r,
                    "loss_history": jnp.asarray(
                        data["loss_history"][i, : r["n_steps"]]
                    ),
                    "rel_l2_history": jnp.asarray(data["rel_l2_history"][i, :n_checks]),
                    "metric_steps": jnp.asarray(
                        data["metric_steps"][i, :n_checks], dtype=int
                    ),
                    "u": jnp.asarray(data["u"][i]),
                }
            )
    return runs


# ---------- Array helpers ----------


def _pad(rows) -> Array:
    """Ragged per-seed curves as one (n_seeds, max_len) array, NaN-padded.

    Early stopping makes seeds stop at different steps; the plots use
    nan-aware reductions, so past a seed's end only the others count.
    """
    n = max(len(r) for r in rows)
    return jnp.stack(
        [
            jnp.pad(
                jnp.asarray(r, dtype=float), (0, n - len(r)), constant_values=jnp.nan
            )
            for r in rows
        ]
    )


def _common_steps(runs: list[Run]) -> tuple[Array, Array]:
    """Per-seed error curves interpolated onto one shared step axis.

    Early stopping ends each stage at a different step for each seed, so the
    i-th check of two seeds can be thousands of steps apart; stacking the
    curves by check index would misalign them.
    """
    steps = jnp.unique(jnp.concatenate([r["metric_steps"] for r in runs]))
    curves = jnp.stack(
        [
            jnp.interp(
                steps,
                r["metric_steps"],
                r["rel_l2_history"],
                left=jnp.nan,
                right=jnp.nan,
            )
            for r in runs
        ]
    )
    return steps, curves


# ---------- Several runs ----------


def load_models(run_dir, name, model_cfg, seeds, wrap=None):
    return [load_model(run_dir, name, model_cfg, seed, wrap=wrap) for seed in seeds]


def map_runs(all_results, fn):
    return {
        n_nets: {
            name: jnp.stack([fn(run) for run in runs]) for name, runs in results.items()
        }
        for n_nets, results in all_results.items()
    }


def _run_value(run, key):
    return run[key] if key in run else run["metrics"][key]


def split_table(all_results, names, columns):
    widths = [int(fmt.split(".")[0]) for _, _, fmt in columns]
    header = f"{'model':<18}{'networks':>9}{'params':>8}" + "".join(
        f"{title:>{w}}" for (title, _, _), w in zip(columns, widths)
    )
    lines = ["median over seeds", "", header, "-" * len(header)]
    for name in names:
        for n_nets, results in all_results.items():
            runs = results[name]
            cells = "".join(
                f"{float(jnp.median(jnp.array([_run_value(r, key) for r in runs]))):>{fmt}}"
                for _, key, fmt in columns
            )
            lines.append(f"{name:<18}{n_nets:>9}{runs[0]['n_params']:>8}" + cells)
    return "\n".join(lines)


# ---------- FEM references ----------


def load_fem(run_dir, methods, corner_radius):
    fem = {}
    for method in methods:
        with jnp.load(Path(run_dir) / "results" / f"{method}.npz") as data:
            d = {k: jnp.asarray(data[k]) for k in data.files}
        corner = jnp.linalg.norm(d["pts"], axis=1) < corner_radius
        d["rel_l2"] = jnp.array([rel_l2_error(u, d["u_exact"]) for u in d["u"]])
        d["corner"] = jnp.array(
            [rel_l2_error(u[corner], d["u_exact"][corner]) for u in d["u"]]
        )
        fem[method] = d
    return fem


def net_errors(run_dir, models, u_exact, corner):
    results = load_results(run_dir)
    nets = {}
    for model in models:
        if model not in results:
            continue
        runs = results[model]
        if runs[0]["u"].shape != u_exact.shape:
            raise ValueError(f"{run_dir} uses other evaluation points than the FEM")
        nets[model] = dict(
            rel_l2=jnp.array([rel_l2_error(r["u"], u_exact) for r in runs]),
            corner=jnp.array(
                [rel_l2_error(r["u"][corner], u_exact[corner]) for r in runs]
            ),
            n_params=runs[0]["n_params"],
            u=median_prediction(runs),
        )
    return nets


def fem_table(tables, nets, methods, model_labels, n_levels):
    omegas = list(tables)
    lines = ["FEM convergence rates p, error ~ dofs^-p", ""]
    lines.append(f"{'omega':>6}{'lambda':>8}" + "".join(f"{m:>13}" for m in methods))
    for o in omegas:
        lines.append(
            f"{o:>6}{180 / o:>8.3f}"
            + "".join(
                f"{convergence_rate(tables[o][m]['n_dofs'], tables[o][m]['rel_l2_mesh'], n_levels):>13.2f}"
                for m in methods
            )
        )
    lines += ["", "dofs each FEM method needs to match the network's median error", ""]
    lines.append(
        f"{'omega':>6}  {'network':<30}{'rel L2':>11}"
        + "".join(f"{m:>13}" for m in methods)
    )
    for o in omegas:
        for (run_label, model), m in nets[o].items():
            target = float(jnp.median(m["rel_l2"]))
            cells = ""
            for method in methods:
                d = tables[o][method]
                n = dofs_to_reach(d["n_dofs"], d["rel_l2"], target)
                cells += f"{'-' if n is None else f'{n:.0f}':>13}"
            name = f"{model_labels[model]} ({run_label})"
            lines.append(f"{o:>6}  {name:<30}{target:>11.3e}{cells}")
    return "\n".join(lines)
