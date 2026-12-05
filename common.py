import numpy as np, pandas as pd, time, pickle, json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
F1=['N','P','K','temperature','humidity','ph','rainfall']
def load1():
    d=pd.read_csv(DATA_DIR / "Crop_recommendation.csv"); X=d[F1].values.astype(float)
    cls=sorted(d.label.unique()); y=d.label.map({c:i for i,c in enumerate(cls)}).values
    return X,y,cls
NUM2=['Nitrogen','Phosphorus','Potassium','pH','Rainfall','Temperature']
def load2(drop_link=True):
    d=pd.read_csv(DATA_DIR / "Crop_and_fertilizer_dataset.csv")
    for c in ['District_Name','Soil_color','Crop','Fertilizer']: d[c]=d[c].str.strip()
    X=pd.get_dummies(d[NUM2+['Crop','Soil_color','District_Name']],columns=['Crop','Soil_color','District_Name'],dtype=float)
    fcls=sorted(d.Fertilizer.unique()); y=d.Fertilizer.map({c:i for i,c in enumerate(fcls)}).values
    return d,X,y,fcls
