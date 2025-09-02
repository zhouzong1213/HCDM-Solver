# Large-Scale Combinatorial Optimization Solvers via Conditional Diffusion Models on Hypergraphs

See ["Large-Scale Combinatorial Optimization Solvers via Conditional Diffusion Models on Hypergraphs"](link) for the paper associated with this codebase.

![Alt text](HCDM_Framework.png?raw=true "HCDM Framework")

## Setup

```bash
conda env create -f environment.yml
conda activate hcdm
```

## Codebase Structure

* `hcdm/pl_meta_model_hyper.py`: the code for a meta pytorch-lightning model for hypergraph training and evaluation.
* `hcdm/pl_hyper_model.py`: the code for hyper_MaxCut/MaxCut/normal_hyper_MIS/strong_hyper_MIS/MIS problems
* `hcdm/trian_hyper.py`: the handler for hypergraph training and evaluation

## Data

Please check the `data` folder.

## Reproduction

Please check the [reproducing_scripts](reproducing_scripts.md) for more details.

## Pretrained Checkpoints

Please download the pretrained model checkpoints from [here](https://drive.google.com/drive/folders/137CN3AFkJoxTuAQAZYvP8EObwnna6mgY?usp=drive_link).

## Reference

If you found this codebase useful, please consider citing the paper:

```
bib_link
```
