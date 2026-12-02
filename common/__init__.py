"""Code shared by several pipeline steps of the paper reproduction.

Modules:
    messages     progress messages in the "[TAG] text" style used by every script
    files        file checksums, including the source fingerprint stored in the ledger
    significance DS junctions and DE genes at a posterior expected false discovery rate
    stats        correlations and residuals after regression on covariates
    arrays       reading sparse layers straight from a .h5mu file
    leafcutter   LeafCutter intron names and count tables
    celltypes    cell-type pair groups, and matching cell types between the AB and EasySci atlases
    config       the pipeline settings in config/, as one dictionary

Scripts import these with the repository root on the Python path. To run a script by hand, first
`export PYTHONPATH=<repository root>`.
"""
