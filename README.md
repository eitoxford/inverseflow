# InverseFlow

This repository contains the official implementation of [Inverse Folding with Assignment Flow Matching](https://arxiv.org/abs/2612.22708) by [François Rozet](https://github.com/francois-rozet), [David Narganes-Carlon](https://github.com/davidnarganes) and [Flaviu Cipcigan](https://github.com/flaviucipcigan).

InverseFlow designs amino acid sequences for proteins and protein complexes from their backbones, with optional context from nearby ligands, ions, and nucleic acids. It uses assignment flow matching to update all residues in parallel in continuous probability space.

## Installation and usage

With [uv](https://docs.astral.sh/uv) and Python 3.13, install the runtime dependencies

```sh
uv sync --locked
```

### Download checkpoints

Download a checkpoint ZIP from the model table, and extract it into a directory.

```sh
mkdir -p models
unzip -j inverseflow_v1_010.zip -d models/inverseflow_v1_010
```

All models use protein backbones. Models trained with molecular context also use nearby ligands, ions and nucleic acids. Both model types are available with 0.02 Å or 0.10 Å of coordinate noise applied during training. The usage examples use the 0.10 Å checkpoint with molecular context.

| Model input | Training noise | Checkpoint |
| --- | ---: | --- |
| Backbone + molecular context | 0.10 Å | [`inverseflow_v1_010.zip`](https://github.com/eitoxford/inverseflow/releases/download/v1.0/inverseflow_v1_010.zip) |
| Backbone + molecular context | 0.02 Å | [`inverseflow_v1_002.zip`](https://github.com/eitoxford/inverseflow/releases/download/v1.0/inverseflow_v1_002.zip) |
| Backbone only | 0.10 Å | [`inverseflow_v1_010_noctx.zip`](https://github.com/eitoxford/inverseflow/releases/download/v1.0/inverseflow_v1_010_noctx.zip) |
| Backbone only | 0.02 Å | [`inverseflow_v1_002_noctx.zip`](https://github.com/eitoxford/inverseflow/releases/download/v1.0/inverseflow_v1_002_noctx.zip) |

### Design sequences

InverseFlow takes PDB or mmCIF structures and writes sampled protein sequences to FASTA.

```sh
uv run inverseflow ifold backbone1.cif backbone2.cif --output sequences.fasta \
  --model models/inverseflow_v1_010 --device cuda --autocast bfloat16
```

For mmCIF files that define biological assemblies, the first one is loaded. Each FASTA record contains the chains of one design, separated by `:`. Missing and unresolved positions within an observed chain are written as `-`.

By default, `ifold` generates one design (`--samples 1`) per structure using 32 exponential Adams-Bashforth steps (`--solver ab2 --steps 32`). Use `--start-temperature` (default `1`) to tune sequence diversity through the initial Dirichlet noise. On CUDA GPUs with native [bfloat16](https://wikipedia.org/wiki/Bfloat16_floating-point_format) support, we recommend `--autocast bfloat16` to speed up inference. Use `--compile` for large workloads, where faster inference can offset the upfront compilation cost.

Use `--help` for all options and defaults. The released models were trained with every residue identity masked, so use them without `--fixed-residues`.

### Score candidate sequences

InverseFlow scores candidate sequences from a FASTA file against a PDB or mmCIF structure and writes one score per record to CSV.

```sh
uv run inverseflow iscore backbone.cif candidates.fasta --output scores.csv \
  --model models/inverseflow_v1_010 --device cuda --autocast bfloat16
```

Candidate sequences use the same colon-separated chain layout as `ifold` output. Gaps are allowed at unresolved backbone positions, which are excluded from scoring.

By default, `iscore` sums the candidate residue log probabilities under the denoising posterior at the base endpoint (`--score sum_log_prob`). Use `--score mean_prob` for the mean probability assigned to the candidate residues at resolved positions.

Use `--help` for all options and defaults.

### Evaluate designs

`protein.metrics` provides the implementation of the metrics from the InverseFlow evaluation, including native recovery, diversity, distance-binned pair recovery and correlation, hydrophobic and charge burial, charge pairing, and backbone RMSD. Computing the refolding rate also requires a separate folding oracle to predict structures from the designed sequences. These metrics are available through the Python API.

## License

InverseFlow is released under the [MIT License](LICENSE). Parts of `inverseflow.nn` are adapted from the [Azula](https://github.com/probabilists/azula) project, which is also MIT-licensed. See [NOTICE](NOTICE).

## Citation

If you use InverseFlow in your research, please cite

```bib
@misc{rozet2026inverse,
  title={Inverse Folding with Assignment Flow Matching},
  author={François Rozet and David Narganes-Carlon and Flaviu Cipcigan},
  year={2026},
  url={https://arxiv.org/abs/2612.22708},
}
```
