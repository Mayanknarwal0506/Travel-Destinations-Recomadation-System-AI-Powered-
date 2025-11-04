import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import os
import torch

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import sigmoid_kernel

from pywebio.input import *
from pywebio.output import *
from pywebio.platform.flask import webio_view
from pywebio import STATIC_PATH
from flask import Flask

from transformers import pipeline

# ------------------ Configuration ------------------

# Set Hugging Face token
os.environ["HUGGINGFACEHUB_API_TOKEN"] = "travelchatbot"

# Load Hugging Face chatbot
# Load Hugging Face chatbot with a better model
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "sshleifer/tiny-gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
chatbot = pipeline("text-generation", model=model, tokenizer=tokenizer)





# Flask app
app = Flask(__name__)
BASE_IMAGE_PATH = os.path.join(os.getcwd(), 'DestinationPics')

# ------------------ Load Data ------------------

df = pd.read_csv('travel_destinations.csv')
cities = list(df['City'])
description = list(df['description'])

index_destination_dict = {i: df.loc[i]['City'] for i in range(len(df))}
destination_index_dict = {df.loc[i]['City']: i for i in range(len(df))}

df1 = pd.read_csv('destinations_with_processed_text.csv')
corpus = df1['processed_text']


# ------------------ Core Functions ------------------

def previously_visited_destination(prev_city):
    df2 = pd.read_csv('destinations_with_processed_text.csv')
    corpus = df2['processed_text']
    tv = TfidfVectorizer()
    X = tv.fit_transform(corpus)
    vectors = X.toarray()
    correlationMatrix = sigmoid_kernel(vectors, vectors)

    idx = destination_index_dict[str(prev_city)]
    similarity_list = [(similarity, i) for i, similarity in enumerate(correlationMatrix[idx])]
    return sorted(similarity_list, reverse=True)


def free_text_based_query():
    free_text = textarea('Enter a free text', rows=3, placeholder='e.g. snow winter trekking, lake boating tiger...')
    number_of_recommendations = input("Enter the number of recommendations", type=NUMBER)

    # Text Preprocessing
    processed_query = re.sub(r"http\S+", ' ', str(free_text))
    processed_query = re.sub('[^a-zA-Z0-9]', ' ', processed_query)
    processed_query = processed_query.lower().split()

    wl = WordNetLemmatizer()
    processed_query = [wl.lemmatize(word, pos='v') for word in processed_query if word not in stopwords.words('english')]
    processed_query = ' '.join(processed_query)

    new_corpus = list(corpus)
    new_corpus.append(processed_query)

    cv = CountVectorizer()
    new_X = cv.fit_transform(new_corpus)
    new_vectors = new_X.toarray()

    new_correlationMatrix = sigmoid_kernel(new_vectors, new_vectors)
    list_of_tuples = [(new_correlationMatrix[-1][i], i) for i in range(len(df))]

    recommendation_list = [index_destination_dict[i] for _, i in sorted(list_of_tuples, reverse=True)]
    final_rec = recommendation_list[:int(number_of_recommendations)]

    # ✅ Loop through recommended cities
    for city in final_rec:
        matched_rows = df[df['City'].str.strip().str.lower() == city.strip().lower()]

        if not matched_rows.empty:
            price = matched_rows['Avg Expense Per Day'].values[0]
            link = matched_rows['link 1'].values[0]
        else:
            price = "N/A"
            link = "#"

        put_html('<hr>')
        put_markdown(f"### 🌆 *{city}*")
        put_text(f"💰 Avg Expense per Day: ₹{price}")
        put_markdown(f"[🔗 More Info]({link})")

        pic_path = os.path.join(BASE_IMAGE_PATH, f"{city}.jpg")
        try:
            img = open(pic_path, 'rb').read()
            put_image(img, width='100%')
        except:
            put_text(f"(Image not found: {pic_path})")



def chat_with_ai():
    put_markdown("### Ask anything about travel!")
    user_question = input("Your question:", type=TEXT)

    with put_loading():
        try:
            hf_response = chatbot(user_question, max_length=100)[0]['generated_text']
        except Exception as e:
            hf_response = f"(HuggingFace Error: {str(e)})"

    put_markdown(f"**Chatbot Answer:**\n{hf_response}")


def select_recommendation_system():
    option = select('Which type of recommendation system would you prefer?', [
        'Recommendation based on free text-based query',
        'Recommendations similar to previously visited destination'
    ])
    if option == 'Recommendation based on free text-based query':
        free_text_based_query()
    else:
        prev_city = select('Select the previously visited travel destination', cities)
        recommendations_list = previously_visited_destination(prev_city)
        number_of_recommendations = input("Enter the number of recommendations", type=NUMBER)
        for element in recommendations_list[:number_of_recommendations]:
            city = index_destination_dict[element[1]]

            matched_rows = df[df['City'].str.strip().str.lower() == city.strip().lower()]

            if not matched_rows.empty:
             price = matched_rows['Avg Expense Per Day'].values[0]
             link = matched_rows['link 1'].values[0]
            else:
             price = "N/A"
             link = "#"

            put_html('<hr>')
            put_markdown(f"### 🌆 *{city}*")
            put_text(f"💰 Avg Expense per Day: ₹{price}")
            put_markdown(f"[🔗 More Info]({link})")

            pic_path = os.path.join(BASE_IMAGE_PATH, f"{city}.jpg")
            try:
                img = open(pic_path, 'rb').read()
                put_image(img, width='100%')
            except:
                put_text(f"(Image not found: {pic_path})")




def explore():
    put_markdown('## Please wait! Your request is being processed!')
    put_processbar('bar')
    for i in range(1, 11):
        set_processbar('bar', i / 10)
        time.sleep(0.1)

    for i in range(len(df)):
        city = cities[i]
        put_html('<hr>')
        put_markdown(f"# *`{city}`*")
        pic_path = os.path.join(BASE_IMAGE_PATH, f"{city}.jpg")
        try:
            img = open(pic_path, 'rb').read()
            put_image(img, width='100%')
        except:
            put_text(f"(Image not found: {pic_path})")

    put_markdown("# *In case of copyright issues, please drop an email to `mayanknarwal0506@gmail.com`*")
    try:
        img = open(os.path.join(BASE_IMAGE_PATH, 'India_1.jpg'), 'rb').read()
        put_image(img, width='1500px')
    except:
        put_text("(Image not found: India_1.jpg)")


def choices():
    try:
        logo_path = os.path.join(BASE_IMAGE_PATH, 'logo.jpg')
        img = open(logo_path, 'rb').read()
        put_image(img, width='900px')
    except FileNotFoundError:
        put_text(f"(Image not found: {logo_path})")

    put_markdown('# **Travel Destination Recommendation System**')
    answer = radio("Choose one", options=[
        'Explore Incredible India!',
        'Get Travel Recommendations',
        'Chat with AI Assistant'
    ])

    if answer == 'Explore Incredible India!':
        explore()
    elif answer == 'Get Travel Recommendations':
        put_text("Let's get started!")
        select_recommendation_system()
    elif answer == 'Chat with AI Assistant':
        chat_with_ai()


# ------------------ Run App ------------------

app.add_url_rule('/', 'webio_view', webio_view(choices), methods=['GET', 'POST', 'OPTIONS'])

if __name__ == '__main__':
    app.run(host='localhost', port=8080)
