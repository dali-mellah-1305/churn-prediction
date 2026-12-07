
import numpy as np

from retrain import find_target, load_base, split_base


# Charger le dataset initial
base = load_base()

target = find_target(base)

# Récupérer uniquement les données d'entraînement
train, _ = split_base(base)

# Générer 1500 nouvelles observations
new = train.sample(
    1500,
    replace=True,
    random_state=7
).copy()

rng = np.random.default_rng(7)

# Perturber légèrement les variables continues
for col in new.select_dtypes('number').columns:

    if col != target and new[col].nunique() > 10:

        new[col] = (
            new[col] * rng.normal(1.0, 0.05, len(new))
        ).astype(train[col].dtype)

# Sauvegarder les nouvelles données
new.to_csv('new_data.csv', index=False)

print(len(new), 'lignes écrites dans new_data.csv')
