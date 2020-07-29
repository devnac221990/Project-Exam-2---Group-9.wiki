# Task 1
# Implement text classification on the review’s sentiment dataset using the CNN model.

# a. Include Embedding layer in the design of your models and report if that leads to a better performance
# b. Plot loss of the model and report if you see any overfitting problem
# c. What techniques you can apply to fix the overfitting model

# Program Description:

1.	To import the dataset provided in the file and then load the training and testing data various libraries are imported.
2.	The dataset is based on sentiment reviews, the text data in the file needs to be pre-processed using nltk (natural language text processing).
3.	The train data and test data are separated respectively. 
4.	To avoid the overfitting problem of the model on the test dataset and get good results we apply early stopping which will stop the model execution once the improvement in the model stops improving.
5.	The text data is cleaned by removing non-alphabetic data, tokenizing words and also applying lemmatization
6.	We apply sequential model to build and create layers.
7.	The text data in the phrase column of the dataset.
8.	The number of unique words are fetched from the dataset.
9.	The padding of sequences is done so that the different length of the review sentences can be equalised.
10.	After padding the sequences the dataset is ready for CNN model.
11.	The CNN model is composed of convolutional layers and a dropout number is provided with activation relu. 
12.	To calculate the loss function categorical cross entropy is used.  
13.	History object is used to plot loss and validation loss.
14.	The accuracy is 67.40 % and validation accuracy is 63.99%.

# Program/ Source Code:

-importing libraries for execution
import numpy as np
import pandas as pd
import nltk
nltk.download('punkt')
nltk.download('wordnet')
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from bs4 import BeautifulSoup
import re
from keras.utils import to_categorical
import random
import tensorflow
from sklearn.model_selection import train_test_split
from keras.preprocessing import sequence
from keras.preprocessing.text import Tokenizer
from keras.layers import Dense,Dropout,Embedding,Conv1D,MaxPooling1D,Flatten
from keras.callbacks import EarlyStopping
from keras.losses import categorical_crossentropy
from keras.optimizers import Adam
from keras.models import Sequential
from tqdm import tqdm
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='bs4')
lemmatizer = WordNetLemmatizer()
- set the random seed for the session

tensorflow.random.set_seed(123)
random.seed(123)
- Import the training and testing data
train_data = pd.read_csv("train.tsv", sep="\t")
test_data = pd.read_csv("test.tsv", sep="\t")

- print the data head for training and testing dataset
print(train_data.head())
train_data.shape
test_data.head()

- Clean the sentences for processing data
def clean_sentences(df):
    reviews = []
- to remove unnecessary content from the data
    for sent in tqdm(df['Phrase']):

        review_textdata = BeautifulSoup(sent).get_text()

        # syntax to remove the non alphanetical characters from the text
        review_textdata = re.sub("[^a-zA-Z]", " ", review_textdata)

        # Syntax to tokenise the sentences in the dataset
        words = word_tokenize(review_textdata.lower())

        # Syntax to lemmarize the words in the data
        lemma_words = [lemmatizer.lemmatize(i) for i in words]

        reviews.append(lemma_words)
- return the dataset with the above functions applied
    return (reviews)


- The dataset with the clean text is retrieved for further implementation of the model
train_sentences = clean_sentences(train_data)
test_sentences = clean_sentences(test_data)
print(len(train_sentences))
print(len(test_sentences))

tar=train_data.Sentiment.values
y_target=to_categorical(tar)
num_classes=y_target.shape[1]

X_train,X_val,y_train,y_val=train_test_split(train_sentences,y_target,test_size=0.2,stratify=y_target)

-Initialization needed for tokenization

unique_words = set()
len_max = 0

for sent in tqdm(X_train):

    unique_words.update(sent)

    if (len_max < len(sent)):
        len_max = len(sent)

- to fetch the number of uniques words and get it printed
print(len(list(unique_words)))
print(len_max)

tokenizer = Tokenizer(num_words=len(list(unique_words)))
tokenizer.fit_on_texts(list(X_train))
X_train = tokenizer.texts_to_sequences(X_train)
X_val = tokenizer.texts_to_sequences(X_val)
X_test = tokenizer.texts_to_sequences(test_sentences)
- we need to make sure to equalise the padding for all the different lengths of the review in the dataset for CNN model.




X_train = sequence.pad_sequences(X_train, maxlen=len_max)
X_val = sequence.pad_sequences(X_val, maxlen=len_max)
X_test = sequence.pad_sequences(X_test, maxlen=len_max)
print(X_train.shape,X_val.shape,X_test.shape)

early_stopping = EarlyStopping(min_delta = 0.001, mode = 'max', monitor='val_accuracy', patience = 2)
callback = [early_stopping]

-Model using Keras CNN
model=Sequential()
model.add(Embedding(len(list(unique_words)),300,input_length=len_max))
model.add(Conv1D(64,5,activation= 'tanh'))
model.add(Dropout(0.5))
model.add(Conv1D(64,5,activation= 'tanh'))
model.add(Dropout(0.5))
model.add(Dense(100,activation='relu'))
model.add(Dropout(0.5))
model.add(MaxPooling1D(pool_size=4))
model.add(Flatten())
model.add(Dense(num_classes,activation='softmax'))
model.compile(loss='categorical_crossentropy',optimizer=Adam(lr=0.005),
              metrics=['accuracy'])
model.summary()

history = model.fit(X_train, y_train, validation_data=(X_val, y_val),epochs=10, batch_size=256, verbose=1, callbacks=callback)


-Create count of the number of epochs
epoch_count = range(1, len(history.history['loss']) + 1)

- Visualize learning curve.
plt.plot(epoch_count, history.history['loss'], 'r--')
plt.plot(epoch_count, history.history['val_loss'], 'b-')
plt.legend(['Training Loss', 'Validation Loss'])
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

# Program Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/task 1.py"
[nltk_data] Downloading package punkt to C:\Users\Devna
[nltk_data]     Chaturvedi\AppData\Roaming\nltk_data...
[nltk_data]   Package punkt is already up-to-date!
[nltk_data] Downloading package wordnet to C:\Users\Devna
[nltk_data]     Chaturvedi\AppData\Roaming\nltk_data...
[nltk_data]   Package wordnet is already up-to-date!
Using TensorFlow backend.
   PhraseId  ...  Sentiment
0         1  ...          1
1         2  ...          2
2         3  ...          2
3         4  ...          2
4         5  ...          2

[5 rows x 4 columns]
  0%|          | 0/156060 [00:00<?, ?it/s]C:/Users/Devna Chaturvedi/PycharmProjects/untitled/task 1.py:47: GuessedAtParserWarning: No parser was explicitly specified, so I'm using the best available HTML parser for this system ("lxml"). This usually isn't a problem, but if you run this code on another system, or in a different virtual environment, it may use a different parser and behave differently.

The code that caused this warning is on line 47 of the file C:/Users/Devna Chaturvedi/PycharmProjects/untitled/task 1.py. To get rid of this warning, pass the additional argument 'features="lxml"' to the BeautifulSoup constructor.

  review_textdata = BeautifulSoup(sent).get_text()
100%|██████████| 156060/156060 [00:51<00:00, 3021.24it/s]
100%|██████████| 66292/66292 [00:21<00:00, 3096.17it/s]
156060
66292
100%|██████████| 124848/124848 [00:00<00:00, 1009248.24it/s]
13731
48
(124848, 48) (31212, 48) (66292, 48)
2020-07-29 00:34:51.069151: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX AVX2
Model: "sequential_1"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
embedding_1 (Embedding)      (None, 48, 300)           4119300   
_________________________________________________________________
conv1d_1 (Conv1D)            (None, 44, 64)            96064     
_________________________________________________________________
dropout_1 (Dropout)          (None, 44, 64)            0         
_________________________________________________________________
conv1d_2 (Conv1D)            (None, 40, 64)            20544     
_________________________________________________________________
dropout_2 (Dropout)          (None, 40, 64)            0         
_________________________________________________________________
dense_1 (Dense)              (None, 40, 100)           6500      
_________________________________________________________________
dropout_3 (Dropout)          (None, 40, 100)           0         
_________________________________________________________________
max_pooling1d_1 (MaxPooling1 (None, 10, 100)           0         
_________________________________________________________________
flatten_1 (Flatten)          (None, 1000)              0         
_________________________________________________________________
dense_2 (Dense)              (None, 5)                 5005      
=================================================================
Total params: 4,247,413
Trainable params: 4,247,413
Non-trainable params: 0
_________________________________________________________________
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
Train on 124848 samples, validate on 31212 samples
Epoch 1/10
124848/124848 [==============================] - 86s 690us/step - loss: 1.0651 - accuracy: 0.5758 - val_loss: 1.0562 - val_accuracy: 0.6122
Epoch 2/10
124848/124848 [==============================] - 87s 695us/step - loss: 0.9089 - accuracy: 0.6331 - val_loss: 0.9430 - val_accuracy: 0.6353
Epoch 3/10
124848/124848 [==============================] - 84s 677us/step - loss: 0.8640 - accuracy: 0.6488 - val_loss: 0.9178 - val_accuracy: 0.6344
Epoch 4/10
124848/124848 [==============================] - 88s 703us/step - loss: 0.8396 - accuracy: 0.6609 - val_loss: 0.9081 - val_accuracy: 0.6372
Epoch 5/10
124848/124848 [==============================] - 93s 742us/step - loss: 0.8229 - accuracy: 0.6673 - val_loss: 0.8857 - val_accuracy: 0.6446
Epoch 6/10
124848/124848 [==============================] - 90s 722us/step - loss: 0.8141 - accuracy: 0.6687 - val_loss: 0.8889 - val_accuracy: 0.6401
Epoch 10/10
124849/124848 [==============================] - 90s 717us/step - loss: 0.8059 - accuracy: 0.6740 - val_loss: 0.8981 - val_accuracy: 0.6399

# Result: The accuracy achieved using the model is 67.40 and the validation accuracy is 63.99 
# With the increase in the number of epochs, the loss keeps on decreasing.  

