# Task 3

## In this task we had to do classify images using the CNN model. I chose Monkeys data which has 10 labels - 10 different monkey species.
## I first tried running code without scaling but it gave me really bad results, but scaling is not so bad. 


***

## Data is split into two files so I did not use test train split or stratified shuffle split. Paths indicate the location of the files. I used Image Data Generator for scaling images and then put images as train and test. 
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%203/Code.png?raw=true)

## After that data is fit to the model and compiled.
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%203/compile.png?raw=true)

## Using CNN model it gave pretty good accuracy, but overfitting is still a problem. The results are below.
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%203%20Acc%5B558%5D.png?raw=true)
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%203%5B559%5D.png?raw=true)

## As you see, model accuracy starts decreasing and loss starts increasing so seems like there is overfitting, even though I used the dropout layer.

## Saving the model.
![](https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%203/save.png?raw=true)


# Summary

## In this Task model can predict money species more than 40% accuracy which is not bad for multiclass classification. 





