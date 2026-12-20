# Staged VCR jobs (experimental)

This package prepares a Genkai step chain that allocates one B node (four GPUs)
for query/VCR and one B GPU for the main classifier training. The existing
Aircraft ISOAL protocol uses two C GPUs for VCR and one C GPU for training.
Round 0 has no VCR and uses one GPU. This package does **not** submit, cancel,
or change existing jobs.

## Current script scope

- Frozen `validation_5pct` plans and the entry points listed in
  `stage_runner.py`: Ours, matched Mammal/Insect methods, ICIP Aircraft, and
  Ours cost sweeps, plus two-GPU Aircraft ISOAL. Each entry still runs its own
  plan verifier and round checkpoint validator.
- The adapter preserves the scientific arguments, round-0 indices, validation
  split, VCR cache, and training batch size. Its strict single-GPU allocation
  transform is contained in `stage_runner.py`; the frozen source stays intact.
- The handoff test checks the selected annotation vector, Python/NumPy/PyTorch
  RNG state, and parent checkpoint digest. It does not establish end-to-end
  numerical equivalence or Genkai runtime behavior.

Older protocols outside this list need a separate adapter. Conventional
methods that do not call the VCR fitter do not need this chain. The listed
entry points have passed local script generation; the cluster handoff still
needs a pilot run.

## Feature extraction in the VCR allocation

The staged VCR runner sends each original inference batch to an available
allocated GPU and assembles the features and both heads' probabilities in
train-pool order. It logs elapsed seconds and per-GPU sample counts as
`VCR_FEATURE_EXTRACTION`. Auxiliary fits continue to use the existing worker
pool. Use `--serial-features` on the VCR stage to run the original extractor.
The local CPU comparison covers uneven batches, out-of-order completions,
RNG state and acquisition. Actual multi-GPU throughput remains unmeasured.

## Resized image cache

The staged runner caches the existing decoder's RGB arrays in
`dataset/resized_image_cache` for CUB200, Aircraft, Mammal and Insect-mini.
Each split is built once and shared by the staged jobs in that project.
The cache key records the ordered filenames, original dataset root, decoder
and library versions. The runner compares the source filenames referenced by
the existing train and validation index arrays with their frozen manifests.
Labels, R0 indices, annotation positions and random training transforms follow
their existing code paths. VCR skips test images and keeps its RAM sharing for
train and validation. Approximately 35 GiB is required for one cache version
of all four datasets. Set `ICIP4_IMAGE_CACHE_REVISION` to a new value if
raw images are replaced in place at the same paths.

The first stage needing a split builds its cache. To build it ahead of time
on an appropriate CPU host using the experiment's environment and data roots,
call `image_cache.py --dataset NAME --source FROZEN_SRC --project PROJECT_SRC`.
Pass `--split-plan PATH` to check the corresponding frozen split manifests.
`--verify-order` runs the metadata checks without decoding images. The source
argument selects the same decoder as the staged job.

## Stage boundaries and resume

One experiment has 11 stages. R0 runs training on one GPU. In each later
round, the VCR stage saves the encoder features, uncertainties, VCR scores
and pre-selection RNG to `checkpoints/vcr_inputs_round_<r>.pt`, then releases
its GPU allocation. The one-GPU stage validates those inputs against the
experiment and the previous checkpoint, runs the original selection logic,
and saves the allocation and post-selection RNG to
`checkpoints/query_round_<r>.pt` before main training.

If training stops after selection, the next attempt reads the saved
allocation and restarts the current training round. Earlier versions'
`query_round_<r>.pt` files are compatible. The intermediate feature file
is removed after the allocation is committed. Completed auxiliary fits
remain in the existing VCR task cache.

The scheduler treats the VCR handoff as a successful exit. The one-GPU
stage has a fresh allocation and may wait in the queue.

## Local preparation

```bash
python -m unittest discover -s src/experiments/staged_vcr -p 'test_*.py' -v
python src/experiments/staged_vcr/prepare_step_jobs.py \
  --original-job src/result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr/jobs/bc2171a920aaf2c8/v5m5t0_4g/job.sh \
  --destination src/result/B_100/control/staged_vcr/bise_mammal_r5_seed0_wT
```

The generator writes 11 shell scripts and `stage_manifest.json` into the
destination. It checks shell syntax but does not test Genkai execution. Each
script checks that the remote `stage_runner.py` has the expected SHA-256 and
that the original job inputs still match their frozen hashes. Regenerate the
scripts whenever `stage_runner.py` changes.

`submit_step_chain.py` prints the step commands by default and does not call
`pjsub`. Its `--from-step` option can select a suffix after completed rounds.
Only an explicit `--execute` call submits jobs. The generated dependencies
prevent later steps from starting if the preceding step exits nonzero.

For the currently mirrored B=100 plans, run `prepare_catalog.py --prepare` on
each Genkai account. It inventories original job scripts under
`result/B_100/control/validation_5pct_seed42`, prepares staged scripts only
for outputs without all six committed round checkpoints, and writes
`result/B_100/control/staged_vcr/catalog/catalog.json`. It never calls
`pjsub`; completed experiments are recorded but receive no new scripts.

Before using any step chain, sync `stage_runner.py` and the generated scripts
to the same project paths on Genkai, check that there are no jobs already
writing to the same output, and run one small configuration as a pilot. The
Genkai submission syntax for step jobs is documented by Kyushu University:
https://www.cc.kyushu-u.ac.jp/scp/usage/job/ . The site confirms that
`b-batch,gpu=1` and `b-batch,node=1` are separate valid allocations.
