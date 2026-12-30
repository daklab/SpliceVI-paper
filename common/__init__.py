"""Code shared by several pipeline steps of the paper reproduction.

Modules:
    messages         progress messages in the "[TAG] text" style used by every script
    files            the md5 of a file
    significance     DS junctions and DE genes at a posterior expected false discovery rate
    stats            correlations and residuals after regression on covariates
    arrays           reading sparse layers and single elements straight from a .h5mu file
    leafcutter       LeafCutter intron names and count tables
    celltypes        cell-type pair groups, and matching cell types between the AB and EasySci atlases
    config           the pipeline settings in config/, as one dictionary, and the run's output folder
    jobs             the pipeline's jobs, submitted with sbatch or run one after another on this machine
    run_records      the run record (run_info.json) every job writes
    scvi_models      the latent space of a saved scVI model, and its registration for an atlas
    splicevi_models  saved SpliceVI models: loading, input tensors, decoding with ATSEs hidden, mean depth inputs

Scripts import these with the repository root on the Python path. To run a script by hand, first
`export PYTHONPATH=<repository root>`.
"""
