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

# 导入keras全连接网络模型
model=keras.Sequential()
model.add(Dense(units=10, activation='relu'))
model.add(Dense(units=20, activation='relu'))
model.add(Dense(units=2,activation='softmax'))

# 神经网络编译
model.compile(loss='categorical_crossentropy', optimizer='SGD', metrics=['accuracy'])

# 进行训练
history=model.fit(x_train,y_train_onehot,epochs=100,batch_size=16,verbose=2,validation_data=(x_test,y_test_onehot))
model.save('model.h5')

# 绘制训练集和验证集loss值对比
plt.plot(history.history['loss'],label='train')
plt.plot(history.history['val_loss'],label='val')
plt.title('全连接神经网络loss值图')
plt.legend()
plt.show()

# 绘制训练集和验证集准确率对比图
plt.plot(history.history['accuracy'],label='train')
plt.plot(history.history['val_accuracy'],label='val')
plt.title('全连接网络准确率图')
plt.legend()
plt.show()