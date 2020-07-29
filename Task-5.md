# Task 5
#    Apply Autoencoder on the Cifar_10 dataset and then pass the result of Autoencoder to CNN or LSTM or three layers model to classify data
# a.      Repeat the same thing with PCA (apply PCA on the dataset and then pass the result to CNN or LSTM or three layers model)
# b.     Compare the result of both approach

# Approach:
# Applying Autoencoder
1.	The cifar-10 dataset has been provided which is loaded using deep learning keras library.
2.	The scaling of the dataset is done
3.	The shape of the training and testing dataset is printed.
4.	The train and test image shape is reshaped and the input shape is set to (32,32,3).
5.	The Autoencoder layers are applied to the dataset encompassing encoder, decoder and code layers. 
6.	The padding of sequences is done so that the different length of the sentences can be equalised.
7.	The padding is required to feed the data to CNN model.
8.	Since the dataset consists of multiple labels mean squared error is used and adam optimizer is used.
9.	The sequential model is created to create layers and add set the factors like padding, activation function, input shape of the data and kernel size.
10.	The model is compiled using and fit to training data. 
11.	The accuracy obtained using the autoencoder model is 89% and the validation is accuracy is 89%.

# a)   Repeat the same thing with PCA (apply PCA on the dataset and then pass the result to CNN or LSTM or three layers model):
12.	PCA turns high dimensional data into a low dimensional data.
13.	The cifar-10 dataset has been provided which is loaded using deep learning keras library.
14.	The training and testing images are fetched, and the shape is printed.
15.	 Then we find the total number of labels and various kinds of classes.
16.	The cifar 10 images are plotted using matplotlib. We create a dictionary of class names. 
17.	From the result we can see that the labels frog and image of cat although blurry but the image can be recognized. 
   
18.	We need to standardize the data for applying PCA (Principal component analysis) so scaling of the features of the data is required. 
19.	The maximum and minimum values of  the Cifar-10 training images and normalize the pixels between the values 0 and 1.
20.	Then we reshape the images dimensions from three to 1 to flatten the images.
21.	The size of the data frame is correct since there are 50,000 training images, each having 3072 pixels and an additional column for labels so in total 3073.
22.	The PCA method is created and applied on the training data using fit transform.
23.	For applying deep learning on training and testing images we normalize the dataset and then reshape the data.
24.	The value 0.9 as a parameter to the PCA model which means that PCA will be having 90% variance.
 
25.	We convert the training and testing labels to one-hot encoding vector.
26.	Then the number of epochs, number of classes as well as the batch size is defined for the model to execute.
27.	Then the model is compiled to train the model.
28.	The validation is obtained by using PCA and then applying three layers. 
29.	 The accuracy obtained using this method is 94.65 and validation accuracy is 53.48.

# Program / Source Code:
# Autoencoder

from keras.datasets import cifar10
from keras.layers import Input, Dense,Conv2D,MaxPooling2D,UpSampling2D,BatchNormalization
from keras.models import Model,Sequential
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
(X_train, _), (X_test, _) = cifar10.load_data()
X_train = X_train.astype('float32')/255
X_test = X_test.astype('float32')/255
X_train = X_train.reshape(len(X_train),X_train.shape[1],X_train.shape[2],3)
X_test = X_test.reshape(len(X_test), X_test.shape[1],X_test.shape[2],3)
print(X_train.shape)
print(X_test.shape)
input_img = Input(shape=(32,32,3))

-Encoder
x = Conv2D(16,(3,3), activation='relu', padding='same')(input_img)
x = MaxPooling2D((2,2), padding='same')(x)

x = Conv2D(8,(3,3), activation='relu', padding='same')(x)
x = MaxPooling2D((2,2), padding='same')(x)

x = Conv2D(8,(3,3), activation='relu', padding='same')(x)
encoded = MaxPooling2D((2,2), padding='same', name='encoder')(x)

-Decoder
x = Conv2D(8, (3, 3), activation='relu', padding='same')(encoded)
x = UpSampling2D((2, 2))(x)

x = Conv2D(8, (3, 3), activation='relu', padding='same')(x)
x = UpSampling2D((2, 2))(x)

x = Conv2D(16, (3, 3), activation='relu',padding='same')(x)
x = UpSampling2D((2, 2))(x)

decoded = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)

autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

model = Sequential()

model.add(Conv2D(32, kernel_size=3, strides=1, padding='same', activation='relu', input_shape=(32, 32, 3)))
model.add(BatchNormalization())     # 32x32x32
model.add(Conv2D(32, kernel_size=3, strides=2, padding='same', activation='relu'))      # 16x16x32
model.add(Conv2D(32, kernel_size=3, strides=1, padding='same', activation='relu'))      # 16x16x32
model.add(BatchNormalization())     # 16x16x32
model.add(UpSampling2D())
model.add(Conv2D(32, kernel_size=3, strides=1, padding='same', activation='relu'))      # 32x32x32
model.add(BatchNormalization())
model.add(Conv2D(3,  kernel_size=1, strides=1, padding='same', activation='sigmoid'))   # 32x32x3

model.compile(optimizer='adam', metrics=['accuracy'], loss='mean_squared_error')
model.summary()

autoencoder=Model(input_img, decoded)
autoencoder.summary()
encoder = Model(input_img, encoded)
encoder.summary()
autoencoder.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, X_train,
                epochs=20,
                batch_size=256,
                shuffle=True,
                validation_data=(X_test, X_test))

encoded_imgs = model.predict(X_test)
predicted = model.predict(X_test)
print(predicted)
plt.figure(figsize=(40, 4))
for i in range(10):
    - display original images
    ax = plt.subplot(3, 20, i + 1)
    plt.imshow(X_test[i].reshape(32, 32, 3))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    - display reconstructed images
    ax = plt.subplot(3, 20, 2 * 20 + i + 1)
    plt.imshow(predicted[i].reshape(32, 32, 3))
    - plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

# PCA and three-layer model

- import the libraries to read the dataset and execute the program
import matplotlib as plt
import numpy as np
import pandas as pd

from keras.datasets import cifar10
from sklearn.decomposition import PCA
-training and testing data from cifar10
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
- print the shape of training and testing dataset
print('Traning data shape:', x_train.shape)
print('Testing data shape:', x_test.shape)
y_train.shape,y_test.shape
-fetch the unique number of labels from training data
classes = np.unique(y_train)
nClasses = len(classes)
print('Total number of outputs : ', nClasses)
print('Output classes : ', classes)

import matplotlib.pyplot as plt

label_dict = {
 0: 'airplane',
 1: 'automobile',
 2: 'bird',
 3: 'cat',
 4: 'deer',
 5: 'dog',
 6: 'frog',
 7: 'horse',
 8: 'ship',
 9: 'truck',
}

plt.figure(figsize=[5,5])

- To plot and display the image from the dataset
plt.subplot(121)
curr_img = np.reshape(x_train[0], (32,32,3))

print(plt.title("(Label: " + str(label_dict[y_train[0][0]]) + ")"))
plt.imshow(curr_img)
plt.show()
- to plot and display the image from test dataset
plt.subplot(122)
curr_img = np.reshape(x_test[0],(32,32,3))

print(plt.title("(Label: " + str(label_dict[y_test[0][0]]) + ")"))
plt.imshow(curr_img)
plt.show()
np.min(x_train),np.max(x_train)
-scaling the images
x_train = x_train/255.0
np.min(x_train),np.max(x_train)

x_train.shape
-to reshape the images
x_train_flat = x_train.reshape(-1,3072)
feat_cols = ['pixel'+str(i) for i in range(x_train_flat.shape[1])]
df_cifar = pd.DataFrame(x_train_flat,columns=feat_cols)
df_cifar['label'] = y_train
print('Size of the dataframe: {}'.format(df_cifar.shape))

print(df_cifar.head())
pca_cifar = PCA(n_components=2)
principalComponents_cifar = pca_cifar.fit_transform(df_cifar.iloc[:,:-1])
principal_cifar_Df = pd.DataFrame(data = principalComponents_cifar
             , columns = ['principal component 1', 'principal component 2'])
principal_cifar_Df['y'] = y_train
principal_cifar_Df.head()
print('Explained variation per principal component: {}'.format(pca_cifar.explained_variance_ratio_))

import seaborn as sns
plt.figure(figsize=(16,10))
sns.scatterplot(
    x="principal component 1", y="principal component 2",
    hue="y",
    palette=sns.color_palette("hls", 10),
    data=principal_cifar_Df,
    legend="full",
    alpha=0.3
)
plt.show()

x_test = x_test/255.0
x_test = x_test.reshape(-1,32,32,3)

x_test_flat = x_test.reshape(-1,3072)
pca = PCA(0.9)
pca.fit(x_train_flat)
PCA(copy=True, iterated_power='auto', n_components=0.9, random_state=None,
  svd_solver='auto', tol=0.0, whiten=False)
pca.n_components_
train_img_pca = pca.transform(x_train_flat)
test_img_pca = pca.transform(x_test_flat)
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import np_utils
from keras.optimizers import RMSprop
y_train = np_utils.to_categorical(y_train)
y_test = np_utils.to_categorical(y_test)
batch_size = 128
num_classes = 10
epochs = 20
- create the sequential model and feed the dataset to the model
model = Sequential()
model.add(Dense(1024, activation='relu', input_shape=(99,)))
model.add(Dense(1024, activation='relu'))
model.add(Dense(512, activation='relu'))
model.add(Dense(256, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))
model.summary()
model.compile(loss='categorical_crossentropy',
              optimizer=RMSprop(),
              metrics=['accuracy'])

history = model.fit(train_img_pca, y_train,batch_size=batch_size,epochs=epochs,verbose=1,
                    validation_data=(test_img_pca, y_test))

# Output for Autoencoder:
Train on 50000 samples, validate on 10000 samples
Epoch 1/20
50000/50000 [==============================] - 261s 5ms/step - loss: 0.0074 - accuracy: 0.6590 - val_loss: 0.0277 - val_accuracy: 0.6061
Epoch 2/20
50000/50000 [==============================] - 260s 5ms/step - loss: 0.0017 - accuracy: 0.7708 - val_loss: 0.0057 - val_accuracy: 0.7020
Epoch 3/20
50000/50000 [==============================] - 263s 5ms/step - loss: 0.0011 - accuracy: 0.8023 - val_loss: 0.0011 - val_accuracy: 0.7983
Epoch 4/20
50000/50000 [==============================] - 265s 5ms/step - loss: 8.8871e-04 - accuracy: 0.8213 - val_loss: 8.8343e-04 - val_accuracy: 0.8181
Epoch 5/20
50000/50000 [==============================] - 261s 5ms/step - loss: 7.2274e-04 - accuracy: 0.8364 - val_loss: 0.0011 - val_accuracy: 0.8323
Epoch 6/20
50000/50000 [==============================] - 261s 5ms/step - loss: 6.3652e-04 - accuracy: 0.8477 - val_loss: 7.3620e-04 - val_accuracy: 0.8484
Epoch 7/20
50000/50000 [==============================] - 264s 5ms/step - loss: 5.8356e-04 - accuracy: 0.8552 - val_loss: 6.8308e-04 - val_accuracy: 0.8401
Epoch 8/20
50000/50000 [==============================] - 275s 6ms/step - loss: 5.4768e-04 - accuracy: 0.8610 - val_loss: 5.4513e-04 - val_accuracy: 0.8480
Epoch 9/20
50000/50000 [==============================] - 280s 6ms/step - loss: 4.9803e-04 - accuracy: 0.8648 - val_loss: 4.0529e-04 - val_accuracy: 0.8677
Epoch 10/20
50000/50000 [==============================] - 278s 6ms/step - loss: 4.5618e-04 - accuracy: 0.8673 - val_loss: 5.4471e-04 - val_accuracy: 0.8663
Epoch 11/20
50000/50000 [==============================] - 282s 6ms/step - loss: 4.6053e-04 - accuracy: 0.8673 - val_loss: 4.0792e-04 - val_accuracy: 0.8657
Epoch 12/20
50000/50000 [==============================] - 282s 6ms/step - loss: 4.1338e-04 - accuracy: 0.8715 - val_loss: 3.8943e-04 - val_accuracy: 0.8789
Epoch 13/20
50000/50000 [==============================] - 265s 5ms/step - loss: 3.8926e-04 - accuracy: 0.8733 - val_loss: 3.7604e-04 - val_accuracy: 0.8590
Epoch 14/20
50000/50000 [==============================] - 263s 5ms/step - loss: 3.8975e-04 - accuracy: 0.8747 - val_loss: 3.9238e-04 - val_accuracy: 0.8375
Epoch 15/20
50000/50000 [==============================] - 261s 5ms/step - loss: 3.8744e-04 - accuracy: 0.8775 - val_loss: 3.6366e-04 - val_accuracy: 0.8264
Epoch 16/20
50000/50000 [==============================] - 260s 5ms/step - loss: 3.8310e-04 - accuracy: 0.8779 - val_loss: 3.5757e-04 - val_accuracy: 0.8746
Epoch 17/20
50000/50000 [==============================] - 263s 5ms/step - loss: 3.6407e-04 - accuracy: 0.8799 - val_loss: 3.6146e-04 - val_accuracy: 0.8854
Epoch 18/20
50000/50000 [==============================] - 263s 5ms/step - loss: 3.5967e-04 - accuracy: 0.8814 - val_loss: 3.4899e-04 - val_accuracy: 0.8870
Epoch 19/20
50000/50000 [==============================] - 263s 5ms/step - loss: 3.3726e-04 - accuracy: 0.8828 - val_loss: 3.4906e-04 - val_accuracy: 0.8743
Epoch 20/20
50000/50000 [==============================] - 263s 5ms/step - loss: 3.2019e-04 - accuracy: 0.8870 - val_loss: 6.5272e-04 - val_accuracy: 0.8774

# Output for PCA and three-layer model:

Model: "sequential_1"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
dense_1 (Dense)              (None, 1024)              102400    
_________________________________________________________________
dense_2 (Dense)              (None, 1024)              1049600   
_________________________________________________________________
dense_3 (Dense)              (None, 512)               524800    
_________________________________________________________________
dense_4 (Dense)              (None, 256)               131328    
_________________________________________________________________
dense_5 (Dense)              (None, 10)                2570      
=================================================================
Total params: 1,810,698
Trainable params: 1,810,698
Non-trainable params: 0
_________________________________________________________________
Train on 50000 samples, validate on 10000 samples
Epoch 1/20
50000/50000 [==============================] - 22s 438us/step - loss: 1.6365 - accuracy: 0.4193 - val_loss: 1.4503 - val_accuracy: 0.4833
Epoch 2/20
50000/50000 [==============================] - 22s 439us/step - loss: 1.3185 - accuracy: 0.5334 - val_loss: 1.3413 - val_accuracy: 0.5272
Epoch 3/20
50000/50000 [==============================] - 21s 424us/step - loss: 1.1393 - accuracy: 0.5953 - val_loss: 1.3648 - val_accuracy: 0.5348
Epoch 4/20
50000/50000 [==============================] - 21s 422us/step - loss: 0.9827 - accuracy: 0.6484 - val_loss: 1.3513 - val_accuracy: 0.5480
Epoch 5/20
50000/50000 [==============================] - 22s 435us/step - loss: 0.8355 - accuracy: 0.7002 - val_loss: 1.3506 - val_accuracy: 0.5515
Epoch 6/20
50000/50000 [==============================] - 21s 424us/step - loss: 0.6940 - accuracy: 0.7488 - val_loss: 1.5061 - val_accuracy: 0.5561
Epoch 7/20
50000/50000 [==============================] - 21s 423us/step - loss: 0.5688 - accuracy: 0.7984 - val_loss: 1.7400 - val_accuracy: 0.5492
Epoch 8/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.4667 - accuracy: 0.8349 - val_loss: 1.9563 - val_accuracy: 0.5316
Epoch 9/20
50000/50000 [==============================] - 21s 423us/step - loss: 0.3923 - accuracy: 0.8615 - val_loss: 2.1343 - val_accuracy: 0.5441
Epoch 10/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.3360 - accuracy: 0.8831 - val_loss: 2.1786 - val_accuracy: 0.5370
Epoch 11/20
50000/50000 [==============================] - 21s 419us/step - loss: 0.2965 - accuracy: 0.9005 - val_loss: 2.4572 - val_accuracy: 0.5416
Epoch 12/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.2639 - accuracy: 0.9132 - val_loss: 2.4562 - val_accuracy: 0.5530
Epoch 13/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.2404 - accuracy: 0.9208 - val_loss: 2.8350 - val_accuracy: 0.5404
Epoch 14/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.2285 - accuracy: 0.9258 - val_loss: 3.2186 - val_accuracy: 0.5461
Epoch 15/20
50000/50000 [==============================] - 21s 422us/step - loss: 0.2159 - accuracy: 0.9323 - val_loss: 3.4236 - val_accuracy: 0.5473
Epoch 16/20
50000/50000 [==============================] - 22s 446us/step - loss: 0.2077 - accuracy: 0.9350 - val_loss: 3.1887 - val_accuracy: 0.5520
Epoch 17/20
50000/50000 [==============================] - 22s 446us/step - loss: 0.1991 - accuracy: 0.9382 - val_loss: 3.5023 - val_accuracy: 0.5199
Epoch 18/20
50000/50000 [==============================] - 21s 421us/step - loss: 0.1980 - accuracy: 0.9406 - val_loss: 3.1424 - val_accuracy: 0.5361
Epoch 19/20
50000/50000 [==============================] - 21s 423us/step - loss: 0.1848 - accuracy: 0.9445 - val_loss: 3.6229 - val_accuracy: 0.5568
Epoch 20/20
50000/50000 [==============================] - 22s 432us/step - loss: 0.1838 - accuracy: 0.9460 - val_loss: 3.7688 - val_accuracy: 0.5424



