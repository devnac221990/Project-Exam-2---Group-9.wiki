# Q4
1)after i need to import the required libraries, prepared data(clean text from punctuation )load The  purpose  of  this  question  is  to  learn  about  text  generation.  Use New  York  Times Comments and Headlines to train a text generation language model which can be used to generate News Headlines. Pass a sample headline or word to the model and predict the generated headline the data news headlines read all .csv files in the folder ,convert file to data frame and check if headline and commentBody exists in columns append to the list .(I put another command just read the article file only ,because when I read all .csv it taked  too much time to handle data(like 10 hours ). As shown in command:
all_headlines = []
# # Read the Articles files only by verifying the file name have 'Articles'
# for filename in os.listdir(filepath):
#     if 'Articles' in filename:
#         # convert file to DataFrame
#         article_df = pd.read_csv(filepath + filename)
#         # returns a list of all headlines in the file
#         all_headlines.extend(list(article_df.headline.values))
# Read all .csv files in the folder, i stopped this one because pc will take to much time
# to handle all the data
for filename in os.listdir(filepath):
    if re.search('\.csv', filename):
        # convert file to DataFrame
        headline_df = pd.read_csv(filepath + filename)
        # returs a list of all headlines in the file
        if 'headline' in headline_df.columns:
            all_headlines.extend(list(headline_df.headline.values))
        elif 'commentBody' in headline_df.columns:
            all_headlines.extend(list(headline_df.commentBody.values))

2)preprocessing data using NLP library
We apply Tokenization which can be used to obtain the tokens and their index in all headlines after that every text in the data converted to sequence of tokens. ( this to predict next word/token). I took ex. Print first10 sequence.
https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%204/Q4%20text_generation%20sourcecode

3) we need to fill the sequence to make all the sequence the same length by using padding in the same time need padding sequence to get predictor and labels. And call the create model to create the sequential method
https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%204/Q4%20text_generation%20sourcecode
https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%204/Q4%20text_generation%20sourcecode
4)build the model by creating the required model. using LSTM for text generation .


Output result: as shown all healines list length as shown

https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%204/Q4%20text_generation%20output1.PNG
https://github.com/devnac221990/Project-Exam-2---Group-9/blob/master/Documentation/Screenshots/Task%204/Q4%20text_generation%20output2.PNG