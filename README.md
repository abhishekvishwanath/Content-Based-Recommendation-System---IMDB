# Movie Recommender System

A content-based movie recommendation system built with Streamlit and scikit-learn. This application recommends movies based on their similarity to a selected movie using natural language processing techniques.

## Features

- **Content-based filtering**: Recommends movies based on genre and plot similarity
- **Interactive UI**: User-friendly interface built with Streamlit
- **Responsive design**: Works on both desktop and mobile devices
- **Movie details**: Shows overview, rating, and release year for each recommendation

## Prerequisites

- Python 3.7+
- pip (Python package manager)

## Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd "Recommendation System - IMDB"
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Make sure you have the following files in your project directory:
   - `app.py`
   - `tmdb_5000_movies.csv`
   - `tmdb_5000_credits.csv` (not used in current version but included for future enhancements)

2. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

3. Open your web browser and navigate to the URL shown in the terminal (usually http://localhost:8501)

4. Use the sidebar to:
   - Select a movie from the dropdown
   - Choose the number of recommendations
   - Click "Get Recommendations" to see similar movies

## How It Works

The recommendation system uses:
- **TF-IDF Vectorization** to convert text data (genres and movie overviews) into numerical features
- **Cosine Similarity** to find the most similar movies based on these features
- **Caching** to improve performance when loading data and computing similarities

## Dataset

The dataset used is TMDB 5000 Movie Dataset, which contains information about 5000+ movies, including:
- Movie titles and overviews
- Genres
- Release dates
- Ratings
- And more

## Future Improvements

- Add user-based collaborative filtering
- Include movie posters and more visual elements
- Add user authentication to save preferences
- Implement a hybrid recommendation system

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
