import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import DATA_PATH, DEMO_PATH, TEST_SIZE, INPUT_SHAPE


def load_and_preprocess():
   
    data = pd.read_csv(DATA_PATH)
    demo = pd.read_csv(DEMO_PATH).rename(columns={"subject ID": "SubjectID"})

    
    data = data.merge(demo, how="inner", on="SubjectID")

    
    data = pd.get_dummies(data)

    
    data.drop(columns=["SubjectID", "VideoID", "predefinedlabel"], inplace=True)

    y = data.pop("user-definedlabeln")
    x = data

  
    x = StandardScaler().fit_transform(x)

    
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=TEST_SIZE, random_state=42)

    
    n_features = INPUT_SHAPE[0]
    x_train = np.array(x_train).reshape(-1, n_features, 1)
    x_test  = np.array(x_test).reshape(-1, n_features, 1)

    return x_train, x_test, y_train, y_test