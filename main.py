import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import heapq

def summarize_text(text, num_sentences=3):
    """
    Summarizes a given text using TF-IDF and cosine similarity.

    Args:
        text (str): The text to be summarized.
        num_sentences (int): The number of sentences to include in the summary.

    Returns:
        str: The summarized text.
    """

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")

    stop_words = set(stopwords.words('english'))
    sentences = sent_tokenize(text)

    word_frequencies = {}
    for word in word_tokenize(text):
        if word.lower() not in stop_words:
            if word.isalpha():
                if word in word_frequencies:
                    word_frequencies[word] += 1
                else:
                    word_frequencies[word] = 1

    sentence_scores = {}
    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in word_frequencies:
                if len(sentence.split(' ')) < 30:
                    if sentence in sentence_scores:
                        sentence_scores[sentence] += word_frequencies[word]
                    else:
                        sentence_scores[sentence] = word_frequencies[word]

    best_sentences = heapq.nlargest(num_sentences, sentence_scores, key=sentence_scores.get)

    return ' '.join(best_sentences)

if __name__ == '__main__':
    legal_document = """
    This Agreement is made and entered into as of January 1, 2024, by and between Acme Corp., a corporation organized and existing under the laws of the State of Delaware, with its principal place of business at 123 Main Street, Anytown, USA ("Acme"), and Beta Inc., a corporation organized and existing under the laws of the State of California, with its principal place of business at 456 Oak Avenue, Anytown, USA ("Beta").

    WHEREAS, Acme is engaged in the business of providing widget manufacturing services; and

    WHEREAS, Beta desires to engage Acme to provide widget manufacturing services;

    NOW, THEREFORE, in consideration of the mutual covenants contained herein, the parties agree as follows:

    1.  Services. Acme shall provide widget manufacturing services to Beta in accordance with the terms and conditions set forth in Exhibit A attached hereto.

    2.  Payment. Beta shall pay Acme for the services provided in accordance with the payment schedule set forth in Exhibit B attached hereto.

    3.  Term and Termination. This Agreement shall commence as of the date first written above and shall continue for a term of one (1) year, unless earlier terminated as provided herein. Either party may terminate this Agreement upon thirty (30) days written notice to the other party.

    4.  Governing Law. This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, without regard to its conflict of laws principles.

    IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.
    """

    summary = summarize_text(legal_document)
    print("Original Document:\n", legal_document)
    print("\nSummary:\n", summary)