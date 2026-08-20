import pandas as pd

df = pd.read_excel("iCARE_TNHT_Mar_MP.xlsx")
df.to_csv("iCARE_TNHT_Mar_MP.csv", index=False)
