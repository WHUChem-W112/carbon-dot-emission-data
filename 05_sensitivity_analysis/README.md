# Sensitivity analyses

Run the following commands from a working copy of the package root:

    python 05_sensitivity_analysis/rebuild_blocks.py .
    python 05_sensitivity_analysis/sensitivity.py .

The first command rebuilds the solute and solvent matrices. The second runs the model comparisons. The files literature_carbon_inputs.jsonl and laboratory_carbon_inputs.jsonl contain molar amounts, carbon counts, and structural descriptors by material role. See metrics.csv for Tables S11 and S12 and formulation_predictions.csv for individual predictions. This directory also contains errors by wavelength interval and apparent full widths at half-maximum for representative scans.
