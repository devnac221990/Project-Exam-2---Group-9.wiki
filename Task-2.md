# Task 2

## In this task we had to use Fetch20Newsgroup data and perform multiclass classification using LSTM layer and Embedding layer.

## Since the data is huge it also needs some cleaning and tokenization. Also, I used nltk library for stopwords.

### These functions serve for reading and tokenizing data
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task2/preprocess.png?raw=true)

## Next I am just calling these functions and tokenizing the texts. Since I use embedding layers I am padding sequences as well, and Also since the data is huge we need to avoid overfitting so I am using Early Stopping callback as well. 

![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task2/Model.png?raw=true)

## Compiling this model gives these results. 
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%202%20Accuracy%5B556%5D.png?raw=true)

## Loss plots below.
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%202%20Loss%5B557%5D.png?raw=true)

# Summary

## Looking at the result we see that running this code on 5 epochs showing us results that accuracy at some point starts decreasing, which indicates overfitting, eventhough preventing methods are applied.



