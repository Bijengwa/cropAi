# CropAI data

## Raw reference data

`../Smart_Farming_Crop_Yield.csv` is the supplied 500-row reference dataset.
It seeds plausible environmental distributions, but it is not an intercrop or
reinforcement-learning dataset.

## Generated training transitions

Run:

```powershell
python scripts/generate_transitions.py --transitions 100000 --seed 42
```

The generator creates one transition per simulated farm week. Each transition
contains the current farm state, action, next-state weather/moisture values,
reward, risk, and terminal yield outputs.

The generated file is an auditable snapshot. PPO training should call the same
farm dynamics online and generate additional experience instead of treating
the CSV as a supervised-learning target.

## Scientific limitation

Crop interaction coefficients and yield equations are model assumptions, not
field-trial measurements. They are deliberately stored in
`configs/crop_parameters.json` so they can be reviewed, cited, and calibrated.
