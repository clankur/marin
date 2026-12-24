# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""grug-routed-partitions arms of the L/G sparse-attention comparison, authored as lazy artifacts.

Same data and optimizer as ``experiments/grug/base/launch.py``. The model interleaves local and global layers
(``layer_pattern="LGLGLGLGLGLG"``): L layers use RoPE and a 32-key sliding window, G layers use no positional
encoding and attend over the whole prefix. Attention is MQA (one KV head). Three arms differ only in the G layers:

- ``dense-mqa``: dense causal attention, the baseline.
- ``partitions-ema``: routed partition attention with EMA query-built centroids, cosine routing, no routing bias
  and a dense warmup (see ``model.routed_partition_attention`` and ``model.update_centroids``).
- ``partitions-frozen``: the same with the centroids frozen at their random init, the control for learned routing.

Arms of other attention variants join the comparison through the same W&B group, ``grug-sparse-lg-4k``.

Each run is a function that returns a typed :class:`Checkpoint` handle addressed by an
explicit ``name@version``. The model, optimizer, data mixture, token budget, and evals
are stated inline; the output path is ``ctx.output_path`` and the TPU is a run-arg, so neither
bears on the artifact's identity.

The grug training mechanism (``GrugRoutedPartitionsLaunchConfig`` + ``build_grug_run_config`` ->
``run_grug``) is grug-specific compute and is kept as-is: the recipe's ``fn`` builds the
Levanter trainer (its checkpointer paths derive from ``output_path``) and dispatches the
training job to Fray. Only the data/validation wiring around it is assembled lazily.
"""

import dataclasses
import os
from dataclasses import dataclass
from datetime import timedelta

import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import LmDataConfig
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.tracker import TrackerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import experiment_main
from marin.experiment.data import mixture
from marin.experiment.namespacing import user_namespaced_name
from marin.training.levanter import resolve_checkpointer_output_path
from marin.training.training import LevanterCheckpoint

from experiments.datasets.nemotron import nemotron_datasets
from experiments.datasets.paloma import paloma_datasets
from experiments.datasets.proofpile import proofpile_dataset
from experiments.datasets.starcoder import starcoder_dataset
from experiments.datasets.uncheatable import uncheatable_datasets
from experiments.grug.routed_partitions.model import CentroidEmaSource, CentroidUpdate, GrugModelConfig
from experiments.grug.routed_partitions.train import GrugEvalConfig, GrugRunConfig, GrugTrainerConfig, run_grug
from experiments.llama import llama3_tokenizer

# The TPU the training job is dispatched onto. A run-arg, not part of the config's
# identity: re-running on a different TPU is the same checkpoint. The launcher step
# runs inline (run_grug dispatches its own Fray job). Every arm of the comparison uses the same slice and batch.
# Routed G layers mask [Q, K] logits; built 1024 queries at a time under remat (`attention_query_chunk`), the train
# step compiles for v5p-64 (32 chips, 16 sequences of 4096 tokens per chip) to an estimated 8.8 GB peak per chip, of
# 95 GB. The dense arm's estimate is 4.6 GB.
_TRAIN_RESOURCES = ResourceConfig.with_tpu("v5p-64")

# Nemotron CC mixture weights: the corpus's TiB proportions, plus starcoder and
# proof-pile at their published weights. Policy lives here, in the experiment.
_NEMOTRON_WEIGHTS = {
    "hq_actual": 0.91351,
    "hq_synth": 2.72,
    "medium_high": 0.82471,
    "medium": 3.38,
    "medium_low": 1.54,
    "low_actual": 0.70123,
    "low_synth": 0.62771,
}
_STARCODER_WEIGHT = 0.25
_PROOFPILE_WEIGHT = 0.055
# The W&B group of every arm of the comparison, across the sparse-attention variants.
_COMPARISON_GROUP = "grug-sparse-lg-4k"


# The layout every arm of the comparison shares: about 379M parameters (116M outside the embeddings), 12 layers
# alternating local RoPE window layers and global NoPE layers, 8 query heads of 128 dims, MQA. With
# route_global=False the G layers are dense: the baseline.
GRUG_LG_DENSE_MQA_MODEL = GrugModelConfig(
    vocab_size=128_256,
    hidden_dim=1024,
    intermediate_dim=3584,
    num_layers=12,
    num_heads=8,
    num_kv_heads=1,
    max_seq_len=4096,
    head_dim=None,
    layer_pattern="LGLGLGLGLGLG",
    route_global=False,
    sliding_window=32,
)

# Routed G layers. With balanced partitions a query at position i reads min(i + 1, 32) + (i + 1 - 32) / 4 keys: 536
# on average over the 4096 positions and 1048 at the last; other variants' arms are sized to the same mean.
# G layers run dense causal attention for the first 500 of the 2000 steps, as every sparse arm of the comparison does.
GRUG_LG_EMA_PARTITIONS_MODEL = dataclasses.replace(
    GRUG_LG_DENSE_MQA_MODEL,
    route_global=True,
    n_partitions=16,
    partition_top_k=4,
    local_window=32,
    router_aux_weight=1e-2,
    router_cosine_temp=10.0,
    router_bias=False,
    centroid_update=CentroidUpdate.EMA,
    centroid_ema_decay=0.99,
    centroid_ema_source=CentroidEmaSource.QUERIES,
    centroid_reseed_fraction=0.1,
    dense_warmup_steps=500,
    attention_query_chunk=1024,
)

# The control: the same routing with the centroids frozen at their random init.
GRUG_LG_FROZEN_PARTITIONS_MODEL = dataclasses.replace(
    GRUG_LG_EMA_PARTITIONS_MODEL, centroid_update=CentroidUpdate.FROZEN
)


@dataclass(frozen=True)
class GrugRoutedPartitionsLaunchConfig:
    """Last-mile run config for the routed-partitions grug variant.

    Keep this as the main entry point for day-to-day edits (model/data/optimizer/trainer/eval knobs).

    The trainer and eval knobs are flat scalars rather than nested
    ``GrugTrainerConfig`` / ``GrugEvalConfig`` objects: those carry
    ``jax.sharding.PartitionSpec`` batch-sharding defaults, which the artifact
    fingerprint cannot serialize. ``build_grug_run_config`` reconstitutes them (with
    their default pspecs) at run time, keeping the sharding plumbing out of the
    artifact's identity.
    """

    model: GrugModelConfig
    data: LmDataConfig
    output_path: str
    run_id: str
    resources: ResourceConfig
    steps: int
    batch_size: int
    seed: int
    mp: str  # jmp policy string, e.g. "params=float32,compute=bfloat16,output=bfloat16".
    tracker: TrackerConfig
    optimizer: OptimizerConfig
    z_loss_weight: float = 1e-4
    ema_beta: float | None = None  # EMA coefficient for eval/checkpoint model; None disables EMA.
    log_every: int = 1
    loss_implementation: str | tuple[str, ...] | None = None  # cross-entropy kernel; None uses the trainer default.
    eval_batch_size: int | None = 512  # None disables perplexity eval.
    steps_per_eval: int = 1000
    max_eval_batches: int = 8
    eval_current: bool = True
    eval_ema: bool = False


def _resolve_run_id(arm: str) -> str:
    """Resolve the arm's run id: `GRUG_RUN_ID` replaces the default prefix, and ferry workflows append `FERRY_DATE`."""
    run_id = f"{os.environ.get('GRUG_RUN_ID', 'grug-sparse-lg')}-{arm}"
    ferry_date = os.environ.get("FERRY_DATE")
    if ferry_date:
        run_id = f"{run_id}-{ferry_date}"
    return run_id


def _resolve_tracker(tracker: TrackerConfig, run_id: str) -> TrackerConfig:
    if isinstance(tracker, WandbConfig):
        return dataclasses.replace(tracker, name=run_id)
    return tracker


def build_grug_run_config(launch: GrugRoutedPartitionsLaunchConfig) -> GrugRunConfig:
    """Map launch knobs onto the trainer's full ``GrugRunConfig``.

    The checkpointer's ``base_path`` and ``temporary_base_path`` derive from
    ``launch.output_path``, so a run resolves its checkpoint locations under the
    region its output path lives in.
    """
    output_path = launch.output_path
    trainer = TrainerConfig(
        id=launch.run_id,
        seed=launch.seed,
        train_batch_size=launch.batch_size,
        num_train_steps=launch.steps,
        profiler=ProfilerConfig(enabled=False, start_step=5, num_steps=100, perfetto_link=False),
        mp=jmp.get_policy(launch.mp),
        tracker=_resolve_tracker(launch.tracker, launch.run_id),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        checkpointer=resolve_checkpointer_output_path(
            CheckpointerConfig(save_interval=timedelta(minutes=10), keep=None),
            output_path,
        ),
    )

    grug_trainer = GrugTrainerConfig(
        trainer=trainer,
        z_loss_weight=launch.z_loss_weight,
        ema_beta=launch.ema_beta,
        log_every=launch.log_every,
        loss_implementation=launch.loss_implementation,
    )

    eval_config = (
        GrugEvalConfig(
            eval_batch_size=launch.eval_batch_size,
            steps_per_eval=launch.steps_per_eval,
            max_eval_batches=launch.max_eval_batches,
            eval_current=launch.eval_current,
            eval_ema=launch.eval_ema,
        )
        if launch.eval_batch_size is not None
        else None
    )

    return GrugRunConfig(
        model=launch.model,
        data=launch.data,
        resources=launch.resources,
        output_path=output_path,
        optimizer=launch.optimizer,
        trainer=grug_trainer,
        eval=eval_config,
    )


def run_grug_routed_partitions_arm(config: GrugRoutedPartitionsLaunchConfig) -> None:
    """Build the full grug run config and dispatch the training job to Fray.

    Runs inline on the launcher; ``run_grug`` submits the job and blocks until it
    completes.
    """
    run_grug(build_grug_run_config(config))


def grug_sparse_lg_arm(
    arm: str, model: GrugModelConfig, *, version: str | None = None
) -> ArtifactStep[LevanterCheckpoint]:
    """One arm of the L/G sparse-attention comparison on the Nemotron mix as a lazy checkpoint.

    Every arm, in this variant and the others, trains on the same data for the same steps with the same optimizer.
    Every component is a :class:`Dataset` handle, so the whole graph lowers via
    :func:`~marin.execution.lazy.lower`. The paloma/uncheatable suites are validation
    (weight 0).
    """
    name = f"grug/sparse-lg-{arm}"
    version = resolve_version(name, version)
    nem = nemotron_datasets(tokenizer=llama3_tokenizer)
    train = {nem[split]: weight for split, weight in _NEMOTRON_WEIGHTS.items()}
    train[starcoder_dataset(tokenizer=llama3_tokenizer)] = _STARCODER_WEIGHT
    train[proofpile_dataset(tokenizer=llama3_tokenizer)] = _PROOFPILE_WEIGHT
    validation = [
        *paloma_datasets(tokenizer=llama3_tokenizer).values(),
        *uncheatable_datasets(tokenizer=llama3_tokenizer).values(),
    ]

    run_id = _resolve_run_id(arm)

    def build_config(ctx: StepContext) -> GrugRoutedPartitionsLaunchConfig:
        return GrugRoutedPartitionsLaunchConfig(
            model=model,
            data=mixture(ctx, train, validation=validation),
            output_path=ctx.output_path,
            run_id=run_id,
            resources=ctx.runtime_arg("train_resources"),
            steps=2_000,
            batch_size=512,
            seed=0,
            mp="params=float32,compute=bfloat16,output=bfloat16",
            tracker=WandbConfig(
                project="marin",
                tags=["grug", "sparse-lg", arm],
                group=_COMPARISON_GROUP,
                name=None,  # filled from run_id in _resolve_tracker
                replicate_path=ctx.output_path,
            ),
            optimizer=AdamConfig(
                learning_rate=3e-3,
                weight_decay=0.1,
                lr_schedule="cosine",
                decay=0.2,
                min_lr_ratio=0.1,
                warmup=1000,
            ),
            z_loss_weight=1e-4,
            ema_beta=None,
            log_every=1,
            eval_batch_size=512,
            steps_per_eval=1000,
            max_eval_batches=8,
            eval_current=True,
            eval_ema=False,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=LevanterCheckpoint,
        run=run_grug_routed_partitions_arm,
        build_config=build_config,
        deps=(*train, *validation),
        runtime_args={"train_resources": _TRAIN_RESOURCES},
    )


def grug_sparse_lg_partitions_arms() -> dict[str, ArtifactStep[LevanterCheckpoint]]:
    """The dense baseline and the two routed-partition arms."""
    return {
        arm: grug_sparse_lg_arm(arm, model)
        for arm, model in (
            ("dense-mqa", GRUG_LG_DENSE_MQA_MODEL),
            ("partitions-ema", GRUG_LG_EMA_PARTITIONS_MODEL),
            ("partitions-frozen", GRUG_LG_FROZEN_PARTITIONS_MODEL),
        )
    }


if __name__ == "__main__":
    experiment_main(grug_sparse_lg_partitions_arms)()
