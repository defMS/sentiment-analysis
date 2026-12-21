import nltk
import lxml.etree
from nltk.tokenize import sent_tokenize
from collections import Counter
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np




#STEP 1: LOAD DATA
files = ["corpus/coscienza_di_zeno.xml", "corpus/senilita.xml","corpus/tre_croci.xml", "corpus/una_donna.xml", "corpus/uno_nessuno_centomila.xml", "corpus/Pinocchio.xml", "corpus/Cuore.xml", "corpus/Promessi_sposi.xml", "corpus/Utopia.xml"]



#STEP 2: PARSING TEI

trees = {}

# Parse each TEI-XML file and store the parsed tree in a dictionary
for file in files:
    trees[file] = lxml.etree.parse(file)


texts = { }

# Extract the textual content from the <body> element of each parsed XML tree
for file , tree in trees.items():

    # Get the root element of the XML document
    root = tree.getroot()

    # Find the TEI body element
    body = root.find('.//{http://www.tei-c.org/ns/1.0}body')


    text = ""

    # Iterate through all elements inside the body
    for elem in body.iter():
        # If the element contains textual content, append it to the string
        if elem.text:
            text += elem.text + " "

    # Save texts in a dictionary
    texts[file] = text
""" 
    # test to see if all the texts are there
print(len(texts))
"""

#STEP 3: TOKENIZATION
sent_texts = {}

#divide text into sentences
for file, text in texts.items():
    sent_texts[file] = sent_tokenize(text, language='italian')

#STEP 3: BUILD A DATAFRAME
dfs = {}

for file, sentences in sent_texts.items():
    df = pd.DataFrame(sentences, columns=['sentence'])
    dfs[file] = df

"""
#to display the first 5 lines of each corpus within the dictionary
for file, df in dfs.items():
    print(f"First 5 rows of {file}:")
    print(df.head())
    print()
 """



#STAP 4:  FIX THE ITALIAN LEXICON
lexicon = []

with open("NRC_IT.txt", encoding="latin-1") as f:
    for line in f:
        #Spaces and carriage returns are removed by using / as a separator
        parts = line.strip().split("/")

        # the second part of the line is taken
        sentiment = parts[1]

        # takes the last part of the line and splits it into individual parts
        words = parts[-1].split()

        #only positive and negative are taken into consideration and not neutral
        if sentiment in ["positive", "negative"]:
            for w in words:
                # each word is lowercased, associated with a feeling, and assigned a fixed score.
                lexicon.append([w.lower(), sentiment, 1])

#build a DataFrame
#transform the lexicon list into a DataFrame
emo_it = pd.DataFrame(lexicon, columns=["word", "emotion", "score"])
word2sent = dict(zip(emo_it['word'], emo_it['emotion']))



#STEP 5: SENTIMENT ANALYSIS
#BAG OF WORDS

#sentiment categories taken into consideration
sentiments = ['positive', 'negative']

for file, df in dfs.items():

    # Text preprocessing, all letters are lowercased and spaces are removed
    df['clean_sentence'] = df['sentence'].str.lower().str.strip()
    df['clean_sentence'] = [
        #every character is scanned, only alphabetic characters or spaces are retained
         ''.join([c for c in t if (c.isalpha() or c.isspace())])
        for t in df['clean_sentence']
    ]
    # Bag-of-words representation: each sentence is turned into a set of words
    df['vocabulary'] = df['clean_sentence'].str.split().apply(set)

    #print(df.head(5))

    # scores, number of positive words and number of negative words for each sentence are saved
    sentiment_scores = []

    for bow in df['vocabulary']:

        #a special dictionary is created to count the elements
        sent_cnts = Counter()

        for word in bow:
            if word in word2sent:
                # word2sent[word] returns the sentiment of the word
                # returns the positive and negative values
                sent_cnts[word2sent[word]] += 1

        # the two counts are saved in order: positive and negative.
        sentiment_scores.append([sent_cnts[s] for s in sentiments])

    #the results are transformed into a DataFrame
    sentiment_scores = pd.DataFrame(sentiment_scores, columns=sentiments)

    #2 columns, positive and negative, are added to the main DataFrame (df)
    df['positive'] = sentiment_scores['positive']
    df['negative'] = sentiment_scores['negative']

    # the final score is calculated
    df['valence'] = df['positive'] - df['negative']

    dfs[file] = df


#SPTEP 6: DRAW A SEPARATE GRAPH FOR EACH NOVEL

for file, df in dfs.items():
    plt.figure(figsize=(20, 5))

    # calculates the window size to use for the moving average, one tenth of the text length is taken
    window_size = len(df['valence']) // 10

    #the moving average is calculated
    df['moving_average'] = df['valence'].rolling(window=window_size, min_periods=1).mean()
    smoothed_values = df['moving_average'].values

    plt.plot(smoothed_values, color='blue', linestyle='-')

    #draw a dashed line at level 0
    plt.axhline(0, linestyle='--', color='grey')

    plt.xlabel('Narrative Time', fontsize=12)
    plt.ylabel('Emotional Valence', fontsize=12)
    plt.title(f"{file} using Transformed Values", fontsize=14)
    plt.show()



#STEP 7: COMBINING THE GRAPHICS OF THE VARIOUS NOVELS
#it helps to compare several novels in the same space by placing their emotional progression on the same level
plt.figure(figsize=(20, 5)) #creiamo un nuovo grafico vuoto

for file, df in dfs.items(): #scorriamo tutti gli elementi del dizionario
    window_size = max(1, len(df) // 10)

    #calculate the moving average of the valence column
    moving_average = df['valence'].rolling(window=window_size, min_periods=1).mean()

    # Normalization of narrative time the index is divided by the length of the novel, thus obtaining a relative position between 0 and 1
    position = df.index / len(df)

    plt.plot(position, moving_average, label=file)

plt.axhline(0, linestyle='--', color='lightgrey')

plt.xlabel('Narrative Time', fontsize=12)
plt.ylabel('Emotional Valence', fontsize=12)
plt.title('Sentiment arcs of the novels', fontsize=14)
plt.legend()
plt.tight_layout()
plt.show()



#STEP 8: QUANTITATIVE COMPARISON OF THE ENDINGS

results = []

for file, df in dfs.items():

    # takes the dataframe's valence column and turns it into a numeric array
    values = df['valence'].dropna().to_numpy()

    # calculate the parsable sentences of the novel
    n = len(values)

    # calculate the size of the text sections to analyze
    first_10_size = max(1, n // 10) #10%
    last_5_size = max(1, int(n * 0.05))  # ultimo 5%
    last_10_size = max(1, int(n * 0.10)) # ultimo 10%
    last_20_size = max(1, int(n * 0.20)) # ultimo 20%

    # the novel portions of the values vector are extracted
    first_10 = values[:first_10_size]
    last_5 = values[-last_5_size:]
    last_10 = values[-last_10_size:]
    last_20 = values[-last_20_size:]
    whole_text = values #salviamo tutto il vettore

    #averages are calculated
    first_10_mean = first_10.mean()
    whole_mean = whole_text.mean()
    last_5_mean = last_5.mean()
    last_10_mean = last_10.mean()
    last_20_mean = last_20.mean()

    # a dictionary is created with all the results of the novel
    results.append({
        'file': file,
        'num_sentences': n,
        'first_10_mean': first_10_mean,
        'whole_mean': whole_mean,
        'last_5_mean': last_5_mean,
        'last_10_mean': last_10_mean,
        'last_20_mean': last_20_mean,
        'last_5_vs_whole': last_5_mean - whole_mean,
        'last_10_vs_whole': last_10_mean - whole_mean,
        'last_20_vs_whole': last_20_mean - whole_mean,
        'last_5_vs_beginning': last_5_mean - first_10_mean,
        'last_10_vs_beginning': last_10_mean - first_10_mean,
        'last_20_vs_beginning': last_20_mean - first_10_mean
    })

# A DataFrame is created and all numbers are rounded to 3 decimal places
results_df = pd.DataFrame(results).round(3)

#show all columns and print the complete table
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print(results_df.to_string(index=False))

# regex for clean names for more readable printouts
results_df['short_file'] = (
    results_df['file']
    .str.replace('corpus/', '', regex=False)
    .str.replace('.xml', '', regex=False)
)


print("")


#1 Ending more positive than the beginning
more_positive_than_beginning = results_df[results_df['last_10_vs_beginning'] > 0]

#2 Ending more negative than the beginning
more_negative_than_beginning = results_df[results_df['last_10_vs_beginning'] < 0]

#3 Ending more positive than the average text
more_positive_than_whole = results_df[results_df['last_10_vs_whole'] > 0]

#4 Overall positive ending
positive_final = results_df[results_df['last_10_mean'] > 0]

#5 Strong signal of a happy ending
happy_ending_signal = results_df[
    (results_df['last_10_mean'] > 0) &
    (results_df['last_10_vs_whole'] > 0) &
    (results_df['last_10_vs_beginning'] > 0)
]

print("The books with a more positive ending than the beginning are:")
print(", ".join(more_positive_than_beginning['short_file']))
print()

print("The books with the most negative endings are:")
print(", ".join(more_negative_than_beginning['short_file']))
print()

print("The books with a more positive ending than the average of the text are:")
print(", ".join(more_positive_than_whole['short_file']))
print()

print("The books with the most positive endings are:")
print(", ".join(positive_final['short_file']))
print()

print("Books that show a strong sign of a happy ending are:")
print(", ".join(happy_ending_signal['short_file']))
print()