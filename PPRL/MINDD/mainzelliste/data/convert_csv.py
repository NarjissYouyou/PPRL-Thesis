import pandas as pd

df = pd.read_excel("MINDD_TNHT_mar_MP.xlsx")
df.to_csv("MINDD_TNHT_mar_MP.csv", index=False)
