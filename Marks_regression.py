## Python Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# DataSEts Creation manually
data = {
    'Hours': [1,2,3,4,5,6,7,8],
    'Score': [35,40,50,55,65,70,75,85]
}

df = pd.DataFrame(data)

X = df[['Hours']]   # independent variable
y = df['Score']     # dependent variable

model = LinearRegression()
model.fit(X, y)

predicted_score = model.predict([[9]])
print(predicted_score)

plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Score")
plt.show()