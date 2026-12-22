# Natural language processing notes

## What NLP is
Natural language processing (NLP) lets a computer work with human language. It joins linguistics, statistics and machine learning. Everyday uses include search engines, email filters, voice assistants and automatic translation. Language is hard for a machine because one word can have several meanings, people leave things unsaid, and grammar rules have many exceptions. Most NLP systems therefore learn from many examples instead of following rules written by hand.

## Stemming and lemmatization
Stemming cuts the ending off a word with simple rules, so "studies" becomes "studi". It is fast, but the result may not be a real word. Lemmatization looks the word up and returns its dictionary form, so "studies" becomes "study" and "better" becomes "good". Lemmatization needs the part of speech and more time, but its output is easier to read. Stemming is often enough for a search engine; lemmatization suits a chatbot.

## Stop words
Stop words are very common words such as "the", "is" and "of". Removing stop words makes the text smaller and lets the rarer words stand out. It is not always safe: in "not good", dropping "not" turns the meaning around. A project should check its own list of stop words before using it, because a word that is noise in one task can matter in another.

## Bag of words and TF-IDF
A bag of words counts how often each word appears in a document and ignores the order. It is simple, but common words get high counts. TF-IDF gives a word a high weight when it is frequent in one document and rare in the others. This makes TF-IDF useful for finding what a document is about. Neither method knows that "car" and "automobile" mean nearly the same thing.

## Word embeddings
A word embedding turns a word into a list of numbers, so that words used in similar places have similar numbers. Word2vec learns embeddings by predicting a word from its neighbours. With embeddings, "king" and "queen" are close together, and so are "car" and "automobile". One weakness of early embeddings is that a word has one vector only, so "bank" of a river and "bank" for money share the same numbers.

## Sentiment analysis
Sentiment analysis decides whether a text is positive, negative or neutral. Companies use it on product reviews and social media posts. A simple method counts positive and negative words from a list; a trained classifier usually does better. Sarcasm is the classic problem for sentiment analysis, because the words say one thing and the writer means the opposite.

## Named entity recognition
Named entity recognition finds the names in a text and labels them as a person, a place, an organisation or a date. In "Aminah joined Petronas in 2019", it should find one person, one organisation and one date. Named entity recognition helps to fill a database from news articles. Mistakes are common when a name is also an ordinary word.

## Machine translation
Machine translation turns a text in one language into another. Older systems translated phrase by phrase from tables; newer ones use a neural network with attention, which looks at the whole sentence. Quality is often measured with the BLEU score, which compares the output with a human translation. Languages with few example texts are still translated poorly.
