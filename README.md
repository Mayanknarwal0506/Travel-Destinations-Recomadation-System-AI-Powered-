# Travel Destination Recommendation System 🌍

This project is a web-based application that recommends Indian travel destinations to users based on their preferences or previously visited places. It combines Natural Language Processing (NLP) with Flask and PyWebIO to provide personalized, image-rich recommendations.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Model](#model)
- [Dataset](#dataset)
- [Technologies](#technologies)
- [Contributing](#contributing)

## Overview
The Travel Destination Recommendation System helps users discover new travel locations across India. It takes either a **free-text query** (like "hill station snow trekking") or a **previously visited destination** and suggests similar destinations.  
The project uses **TF-IDF vectorization** and **Sigmoid Kernel similarity** to calculate how closely each destination matches the user’s input.  

The app is built using **Flask** as the backend web server and **PyWebIO** for creating the interactive front-end interface entirely in Python — no HTML, CSS, or JavaScript required.

## Features
- Recommendation based on **free-text search** (e.g., “hill station snow”).
- Recommendation based on **previously visited destination**.
- **Explore mode** to browse all destinations with images.
- **Interactive UI** built with PyWebIO.
- Uses **Sigmoid Kernel** similarity for recommendation ranking.
- Displays destination images dynamically using absolute paths.

## Installation
1. Clone the repository:
    ```bash
    git clone https://github.com/your-username/Travel-Destination-Recommendation-System.git
    cd Travel-Destination-Recommendation-System
    ```

2. Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Ensure that you have your dataset files:
   - `travel_destinations.csv`
   - `destinations_with_processed_text.csv`

4. DestinationPics..

## Usage
1. Run the Flask application:
 ```bash
 python app.py
 ```

2. Open your browser and go to:
 ```
 http://localhost:8080
 ```

3. Choose one of the options:
- **Explore Incredible India!** → View all destinations.
- **Get Travel Recommendations** → Get personalized suggestions based on text or past visits.

## Model
- **Vectorization:**  
TF-IDF or CountVectorizer converts text descriptions into numerical feature vectors.

- **Similarity Measurement:**  
The **Sigmoid Kernel** function from `sklearn.metrics.pairwise` is used to compute similarity between the query and all destination vectors.

Formula:
\[
K(A, B) = \tanh(\alpha (A \cdot B) + c)
\]
where \(A \cdot B\) is the dot product of two TF-IDF vectors.

## Dataset
The project uses two main CSV files:

1. **travel_destinations.csv**  
Contains the list of Indian destinations and their raw descriptions.
| City | Description |
|------|--------------|
| Manali | A beautiful hill station with snow and trekking... |

2. **destinations_with_processed_text.csv**  
Contains preprocessed and lemmatized descriptions used for vectorization.  
| City | processed_text |
|------|----------------|
| Manali | manali beautiful hill station snow trek |

Images for each city are stored in the `/DestinationPics/` folder and are displayed dynamically in the web interface.

## Technologies
- **Backend:** Flask  
- **Frontend:** PyWebIO  
- **NLP:** NLTK (for stopwords and lemmatization)  
- **Feature Extraction:** TF-IDF / CountVectorizer  
- **Similarity Calculation:** Sigmoid Kernel (scikit-learn)  
- **Visualization:** Matplotlib (optional, for analysis)
- **Languages:** Python 3.x

## Contributing
Contributions are welcome!  
If you’d like to improve the system or add more destinations, feel free to:
1. Fork the repository.
2. Make your changes.
3. Submit a pull request.

---

###  Future Improvements
- Integrate real-time APIs (TripAdvisor, Google Places).
- Add user authentication for personalized travel history.
- Use a deep learning-based embedding model (e.g., Sentence Transformers) for better similarity accuracy.
- Deploy on a cloud service with containerization (Docker + AWS).

---

**Author:** *Mayank Narwal*  
For inquiries: `mayanknarwal0506@gmail.com`

