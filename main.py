import pandas as pd
import numpy as np
from narwhals import dtypes
from numpy.f2py.auxfuncs import isstring
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def mapping(Data):
    mapper = {}
    counter = 0
    for i in Data:
        mapper[i] = counter
        counter += 1
    return mapper


def run():
    df_mat = pd.read_csv('student-mat.csv',sep=';',usecols=['age','Medu','Fedu','studytime','health','absences','G1','G2','G3'])
    df_por = pd.read_csv('student-por.csv',sep=';')
    print(df_mat.info())
    cleanDf_mat = df_mat.copy()
    for i in df_mat.columns:
        if df_mat[i].dtype == 'str' :
            cleanDf_mat[i] = cleanDf_mat[i].map(mapping(df_mat[i].unique()))
    print(cleanDf_mat.head(5).to_string())

    X = np.array(cleanDf_mat.drop(['G3'], axis=1))
    Y = np.array(cleanDf_mat[['G3']])
    x_train, x_test, y_train, y_test = train_test_split(X,Y, test_size=0.3,random_state=42)
    model = LinearRegression()
    model.fit(x_train, y_train)
    print(y_test[6])
    print(model.predict([x_test[6]]))
    # print(model.score(x_test, y_test))
    # print(x_train[0])
    # print(model.predict([x_test[0]]))
    # print(df_por.info)
if __name__ == '__main__':
    run()

