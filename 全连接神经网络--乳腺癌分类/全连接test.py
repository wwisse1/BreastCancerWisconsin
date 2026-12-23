import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import keras
from keras.layers import Dense
from keras.layers import Dropout
from keras.utils.np_utils import to_categorical
from sklearn.metrics import classification_report
from tensorflow.python.keras.models import load_model

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入数据
dataset=pd.read_csv("data.csv")

# 提取数据特征
X=dataset.iloc[:,2:31]

# 提取标签
Y=dataset['diagnosis'].map({'B':0,'M':1})

# 划分数据集
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)


#onehot转换
y_train_onehot=to_categorical(y_train,2)
y_test_onehot=to_categorical(y_test,2)


# 归一化处理
scaler=MinMaxScaler(feature_range=(0,1))
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

# 导入模型
model=load_model('model.h5')

# 利用模型进行测试
predict=model.predict(x_test)

y_pred=np.argmax(predict,axis=1)
# print(y_pred)

# 将识别的结果转化
result=[]
for i in range(len(y_pred)):
    if y_pred[i]==1:
        result.append('B')
    else:
        result.append('M')
# print(result)

# 给出精确率和召回率
report=classification_report(y_test,y_pred,labels=[0,1],target_names=['M','B'])
print(report)


