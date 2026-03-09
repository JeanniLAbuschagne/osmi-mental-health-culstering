import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load data
df = pd.read_csv("mental-heath-in-tech-2016_20161114.csv")

# Drop columns with >50% missing
to_drop = [c for c in df.columns if df[c].isnull().mean() > 0.50]
to_drop += [c for c in df.columns if 'Why or why not' in c]
df = df.drop(columns=to_drop)

# Fill missing
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

# Encode
parts = []
for col in df.columns:
    if df[col].dtype in ['int64','float64']:
        parts.append(df[[col]])
    elif df[col].nunique() <= 10:
        parts.append(pd.get_dummies(df[col], prefix=col[:15]))

df_enc = pd.concat(parts, axis=1)
df_enc = df_enc.fillna(0)

# PCA
pca = PCA(n_components=30, random_state=42)
X_pca = pca.fit_transform(df_enc.values)

# Dendrogram on 200 random samples
np.random.seed(42)
sample = X_pca[np.random.choice(len(X_pca), 200, replace=False)]
Z = linkage(sample, method='ward')

plt.figure(figsize=(14, 7))
dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90)
plt.axhline(y=Z[-3, 2], color='red', linestyle='--', label=f'Cut for k=4')
plt.xlabel('Sample Index')
plt.ylabel('Ward Linkage Distance')
plt.legend()
plt.tight_layout()
plt.savefig('dendrogram.png', dpi=180)
plt.show()
print("Done!")
```

**To run it:**

1. Put the script and the CSV file in the same folder
2. Open Terminal/Command Prompt
3. Run:
```
pip install pandas numpy matplotlib scipy scikit-learn
python dendrogram.py
