# Training/validation split audit

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`  
Source split: official `train` only; selected columns: `id`, `answer`  
Records parsed: 3155; target validation fraction: 20%; seed: 42

## Leakage checks

Material groups: 3144; records in multi-record groups: 22; largest group: 2
Exact duplicate structure groups: 0; structure-matcher pairs: 11; near matches with nonidentical signatures: 11
Exact duplicate signatures include the supplied lattice and order-independent wrapped species/fractional-coordinate rows at 0.001 precision. The additional pymatgen StructureMatcher uses the settings in the manifest; its near matches are conservative grouping candidates, not proof of identical physical structures.

## Partition sizes and label distributions

Training: 2524 records. Space groups: `{'1': 93, '10': 20, '11': 72, '111': 5, '115': 218, '12': 337, '123': 61, '127': 19, '129': 172, '14': 26, '143': 1, '156': 152, '164': 312, '17': 1, '187': 318, '191': 12, '2': 54, '25': 34, '28': 2, '3': 1, '31': 9, '38': 162, '4': 6, '47': 5, '5': 40, '53': 3, '55': 1, '59': 260, '6': 32, '65': 11, '7': 20, '8': 63, '99': 2}`.
Validation: 631 records. Space groups: `{'1': 24, '10': 4, '11': 17, '111': 2, '115': 55, '12': 84, '123': 16, '127': 4, '129': 43, '14': 7, '156': 39, '164': 77, '187': 80, '191': 4, '2': 14, '25': 8, '28': 1, '31': 2, '38': 41, '4': 1, '47': 1, '5': 10, '55': 1, '59': 65, '6': 8, '65': 2, '7': 5, '8': 15, '99': 1}`.
Species-count labels (train): `{'1': 8, '2': 1605, '3': 816, '4': 95}`
Species-count labels (validation): `{'1': 3, '2': 402, '3': 203, '4': 23}`
Element-presence counts are multi-label record counts; labels absent from validation are `['Cs', 'K', 'Na', 'Rb']`.
Space-group labels absent from validation: `['143', '17', '3', '53']`.

## Interpretation

The 3D space-group label at `symprec=0.01 Å` was used only to stratify the split; it is not an inference feature and is tolerance-sensitive for some structures. Rare classes may be absent from validation because stratification is best-effort and whole groups stay together.
Near-match grouping can conservatively merge distinct polymorphs if the tolerances are too broad. Review reported pairs before interpreting validation metrics.

Manifest: `reports/splits/train_validation_seed42.json`.
Reproduce with `.venv/bin/python scripts/create_train_validation_split.py`.
