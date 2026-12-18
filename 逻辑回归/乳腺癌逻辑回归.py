import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

#读取数据
dataset = pd.read_csv("data.csv")
# print(dataset)

# 提取x
X = dataset.iloc[:,2:31]
# print(X)

# 提取标签
Y = dataset['diagnosis']
# print(Y)

# 数据集划分
x_train, x_test ,y_train ,y_test =train_test_split(X,Y,test_size=0.2)

# 进行数据归一化
sc=MinMaxScaler(feature_range=(0,1))
x_train=sc.fit_transform(x_train)
x_test=sc.fit_transform(x_test)
# print(x_train)

# 逻辑回归模型搭建
lr=LogisticRegression()
lr.fit(x_train,y_train)

# 打印模型参数
# print('w:',lr.coef_)
# print('b:',lr.intercept_)

# 训练好的模型进行推理测试
result=lr.predict(x_test)
# print(result)

# 查看预测结果概率
result_proba=lr.predict_proba(x_test)
# print(result_proba)

# 输出结果的准确率，精确率，f1值
report=classification_report(y_test,result,labels=['M','B'],target_names=None)
print(report)