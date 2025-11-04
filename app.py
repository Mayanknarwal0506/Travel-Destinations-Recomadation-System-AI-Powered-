# ---------------- IMPORTS ----------------
import os, re, time, base64, requests
import numpy as np
import pandas as pd
from flask import Flask
from pywebio.input import *
from pywebio.output import *
from pywebio.platform.flask import webio_view

# HuggingFace + LangChain
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# ---------------- CONFIGURATION ----------------
# Load API tokens from .env file
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")            # Hugging Face API token
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")  # Weather API key

# Zephyr 7B Alpha model (open access)
API_URL = "https://api-inference.huggingface.co/models/openchat/openchat-3.5-1210"

# Initialize Hugging Face pipeline
chatbot = pipeline(
    "text-generation",
    model=model_name,
    token=HF_TOKEN,            # Pass token here for authentication
    max_new_tokens=256
)

# Flask App
app = Flask(__name__)
BASE_IMAGE_PATH = os.path.join(os.getcwd(), 'DestinationPics')

# ---------------- DATA LOADING ----------------
df = pd.read_csv('travel_destinations.csv')
cities = list(df['City'])
index_destination_dict = {i: df.loc[i]['City'] for i in range(len(df))}
destination_index_dict = {df.loc[i]['City']: i for i in range(len(df))}

# Corpus for retrieval (processed text)
rag_df = pd.read_csv('destinations_with_processed_text.csv')
rag_corpus = rag_df['processed_text'].fillna('').tolist()
rag_vectorizer = TfidfVectorizer()
rag_matrix = rag_vectorizer.fit_transform(rag_corpus)

# ---------------- SESSION STATE ----------------
session_data = {
    "visited_cities": [],
    "ratings": [],
    "chat_history": []
}

# ---------------- WEATHER FUNCTION ----------------
def get_weather(city):
    """Fetch weather from OpenWeatherMap API."""
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
        response = requests.get(url).json()
        if response.get("cod") != 200:
            return "Weather not available"
        temp = response["main"]["temp"]
        desc = response["weather"][0]["description"].capitalize()
        return f"{temp}°C, {desc}"
    except:
        return "Weather not available"

# ---------------- RAG RETRIEVAL ----------------
def retrieve_context(query, top_k=3):
    """Return top-k relevant destinations for query using TF-IDF + cosine similarity."""
    query_vec = rag_vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, rag_matrix).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]

    context_parts = []
    for idx in top_indices:
        city = rag_df.iloc[idx]['City'] if 'City' in rag_df.columns else "Unknown"
        desc = rag_df.iloc[idx]['processed_text']
        context_parts.append(f"{city}: {desc}")

    return "\n".join(context_parts)

# ---------------- CHATBOT WITH RAG ----------------
def chat_with_ai():
    put_markdown("### Ask anything about travel!")
    user_question = input("Your question:", type=TEXT)

    # Retrieve context for RAG
    context = retrieve_context(user_question, top_k=3)

    # Combine prompt
    prompt = (
        f"You are a helpful travel assistant.\n"
        f"Use the following travel data as context:\n\n{context}\n\n"
        f"Question: {user_question}\nAnswer:"
    )

    with put_loading():
        try:
            response = chatbot(prompt)[0]['generated_text']
        except Exception as e:
            response = f"(Error: {str(e)})"

    put_markdown(f"**Chatbot Answer (RAG):**\n{response}")
    session_data["chat_history"].append({"question": user_question, "answer": response})

# ---------------- DESTINATION CARDS ----------------
def render_destination_card(city, price, link, rating=4.5):
    """Render card with image, price, weather, rating."""
    weather_info = get_weather(city)
    pic_path = os.path.join(BASE_IMAGE_PATH, f"{city}.jpg")

    # Load image if exists
    if os.path.exists(pic_path):
        with open(pic_path, "rb") as img_file:
            img_data = base64.b64encode(img_file.read()).decode("utf-8")
        image_html = f'<img src="data:image/jpeg;base64,{img_data}" style="width:100%; border-radius:12px;">'
    else:
        image_html = "<div style='padding:40px;text-align:center;color:gray;'>No Image</div>"

    # Google Maps link
    maps_link = f"https://www.google.com/maps/search/{city.replace(' ', '+')}"

    html = f"""
    <div style="border:1px solid #ccc;border-radius:15px;padding:10px;margin:8px;width:300px;box-shadow:2px 2px 8px rgba(0,0,0,0.1)">
        {image_html}
        <h3 style="margin:10px 0;">{city}</h3>
        <p>💰 Avg Expense: ₹{price}</p>
        <p>🌤 Weather: {weather_info}</p>
        <p>⭐ Rating: {rating}/5</p>
        <a href="{link}" target="_blank">🔗 More Info</a> | 
        <a href="{maps_link}" target="_blank">📍 View on Maps</a>
    </div>
    """
    return html

# ---------------- FREE TEXT RECOMMENDATION ----------------
def free_text_based_query(min_budget=0, max_budget=float('inf'), season='Any'):
    free_text = textarea('Enter a free text', rows=3, placeholder='e.g. snow winter trekking...')
    number_of_recommendations = input("Enter the number of recommendations", type=NUMBER)

    # Preprocess query
    processed_query = re.sub(r"[^a-zA-Z0-9]", " ", str(free_text)).lower()

    # Retrieve matches
    context = retrieve_context(processed_query, top_k=10)
    rec_cities = [line.split(":")[0] for line in context.split("\n")]

    # Filter by budget/season
    filtered = []
    for city in rec_cities:
        matched_rows = df[df['City'].str.strip().str.lower() == city.strip().lower()]
        if not matched_rows.empty:
            price = matched_rows['Avg Expense Per Day'].values[0]
            city_season = matched_rows['Best Season'].values[0] if 'Best Season' in matched_rows.columns else 'Any'

            if price < min_budget or price > max_budget:
                continue
            if season != 'Any' and season.lower() not in city_season.lower():
                continue

            filtered.append(city)
        if len(filtered) >= int(number_of_recommendations):
            break

    # Display cards
    cards = []
    for city in filtered:
        matched_rows = df[df['City'].str.strip().str.lower() == city.strip().lower()]
        price = matched_rows['Avg Expense Per Day'].values[0] if not matched_rows.empty else "N/A"
        link = matched_rows['link 1'].values[0] if not matched_rows.empty else "#"
        cards.append(render_destination_card(city, price, link))

    # Show in rows
    rows = [cards[i:i+2] for i in range(0, len(cards), 2)]
    for row in rows:
        put_html("<div style='display:flex;justify-content:center;gap:20px;'>"+ "".join(row) +"</div>")

    # Rating
    user_rating = slider("Rate these recommendations (1-5)", min_value=1, max_value=5, step=1)
    session_data["ratings"].append(user_rating)
    put_text(f"Thanks for rating: {user_rating}/5")

# ---------------- MAIN MENU ----------------
def choices():
    put_html("<h1 style='text-align:center;color:#2b6cb0'>🌏 Travel Destination Recommendation System</h1>")

    # Show history
    if session_data["visited_cities"]:
        put_html("<h3>Your Previously Visited Destinations:</h3>")
        put_text(", ".join(session_data["visited_cities"]))

    if session_data["ratings"]:
        avg_rating = sum(session_data["ratings"]) / len(session_data["ratings"])
        put_html(f"<p>Average Rating Given: {avg_rating:.1f}/5</p>")

    if session_data["chat_history"]:
        put_html("<h3>Your Recent Questions:</h3>")
        for chat in session_data["chat_history"][-3:]:
            put_markdown(f"**Q:** {chat['question']}\n**A:** {chat['answer']}")

    # Menu
    answer = radio("Choose one", options=[
        'Explore Incredible India!',
        'Get Travel Recommendations',
        'Chat with AI Assistant'
    ])

    if answer == 'Explore Incredible India!':
        put_text("Exploring India (loading images)...")
    elif answer == 'Get Travel Recommendations':
        free_text_based_query()
    elif answer == 'Chat with AI Assistant':
        chat_with_ai()

# ---------------- RUN FLASK APP ----------------
app.add_url_rule('/', 'webio_view', webio_view(choices), methods=['GET', 'POST', 'OPTIONS'])

if __name__ == '__main__':
    app.run(host='localhost', port=8080)
