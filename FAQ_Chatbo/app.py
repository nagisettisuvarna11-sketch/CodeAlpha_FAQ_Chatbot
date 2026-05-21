import json
import nltk
import string

from google import genai

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Gemini API Client
client = genai.Client(api_key="AIzaSyA3TlMQQQXxd56zSxuRRfYv9qWc-_82i0I")

# Load FAQs
with open("faqs.json", "r") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# NLP setup
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text preprocessing
def preprocess(text):
    text = text.lower()

    words = word_tokenize(text)

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and word not in string.punctuation
    ]

    return " ".join(words)

# Process FAQ questions
processed_questions = [preprocess(q) for q in questions]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(processed_questions)

print("🤖 Smart AI Chatbot Ready!")
print("Type 'exit' to stop.\n")

# Chat loop
while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    processed_input = preprocess(user_input)

    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, question_vectors)

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    # FAQ response
    if score > 0.3:
        print("Chatbot:", answers[best_match])

    # Gemini AI response
    else:
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=user_input
            )

            print("Chatbot:", response.text)

        except Exception as e:
            print("Chatbot Error:", e)