import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer
import nltk
import ast

# Download required NLTK data
nltk.download('wordnet')

# Set page config
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {font-size: 24px; color: #1f77b4; font-weight: bold; margin-bottom: 20px;}
    .movie-card {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        background-color: #f9f9f9;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .movie-title {font-weight: bold; color: #1f77b4;}
    .movie-overview {color: #555; font-size: 0.9em;}
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess_data():
    # Load the datasets
    movies_df = pd.read_csv('tmdb_5000_movies.csv')
    credits_df = pd.read_csv('tmdb_5000_credits.csv')
    
    # Merge the datasets
    movies_df = movies_df.merge(credits_df, on='title')
    
    # Select relevant columns
    movies_df = movies_df[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    
    # Handle missing values
    movies_df['overview'] = movies_df['overview'].fillna('')
    
    # Function to convert stringified lists to actual lists
    def safe_literal_eval(x):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return []
    
    # Convert stringified lists to actual lists
    for col in ['genres', 'keywords', 'cast', 'crew']:
        movies_df[col] = movies_df[col].apply(safe_literal_eval)
    
    # Extract genre names
    movies_df['genres'] = movies_df['genres'].apply(lambda x: ' '.join([i['name'] for i in x]))
    
    # Extract keywords
    movies_df['keywords'] = movies_df['keywords'].apply(lambda x: ' '.join([i['name'] for i in x]))
    
    # Extract top 3 cast members
    movies_df['cast'] = movies_df['cast'].apply(lambda x: ' '.join([i['name'] for i in x[:3]]))
    
    # Extract director from crew
    def get_director(crew):
        for person in crew:
            if person['job'] == 'Director':
                return person['name']
        return ''
    
    movies_df['director'] = movies_df['crew'].apply(get_director)
    
    # Create content tags by combining relevant features
    movies_df['content_tags'] = movies_df['overview'] + ' ' + movies_df['genres'] + ' ' + movies_df['keywords'] + ' ' + movies_df['cast'] + ' ' + movies_df['director']
    
    # Apply lemmatization
    lemmatizer = WordNetLemmatizer()
    def stem(text):
        return ' '.join([lemmatizer.lemmatize(word) for word in str(text).split()])
    
    movies_df['content_tags'] = movies_df['content_tags'].apply(stem)
    
    return movies_df

def get_recommendations(movie_title, final_df, similarity, top_n=5):
    try:
        movie_index = final_df[final_df['title'] == movie_title].index[0]
        distances = similarity[movie_index]
        similarity_score_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:top_n+1]
        
        recommendations = []
        for i in similarity_score_list:
            recommendations.append(final_df.iloc[i[0]]['title'])
        
        return recommendations
    except IndexError:
        return []

def main():
    st.title("🎬 Movie Recommender System")
    st.markdown("### Discover your next favorite movie!")
    
    # Load and preprocess data
    with st.spinner('Loading and processing movie data...'):
        final_df = load_and_preprocess_data()
        
        # Create count vectorizer
        vectorizer = CountVectorizer(max_features=5000, stop_words='english')
        vectors = vectorizer.fit_transform(final_df['content_tags']).toarray()
        
        # Compute similarity matrix
        similarity = cosine_similarity(vectors)
    
    # Sidebar for user input
    st.sidebar.header("Find Movies")
    selected_movie = st.sidebar.selectbox(
        'Select a movie you like:',
        sorted(final_df['title'].unique().tolist())
    )
    
    num_recommendations = st.sidebar.slider(
        'Number of recommendations:',
        min_value=3, max_value=10, value=5
    )
    
    # Get recommendations
    if st.sidebar.button('Get Recommendations'):
        with st.spinner('Finding similar movies...'):
            try:
                recommendations = get_recommendations(
                    selected_movie,
                    final_df,
                    similarity,
                    num_recommendations
                )
                
                if not recommendations:
                    st.error("No recommendations found. Please try another movie.")
                else:
                    # Display recommendations
                    st.subheader(f"🎬 Movies similar to: {selected_movie}")
                    
                    for movie_title in recommendations:
                        movie_info = final_df[final_df['title'] == movie_title].iloc[0]
                        with st.container():
                            st.markdown(f"""
                            <div class="movie-card">
                                <div class="movie-title">{movie_info['title']}</div>
                                <div class="movie-overview">{movie_info['overview'] if pd.notnull(movie_info['overview']) else 'No overview available.'}</div>
                            </div>
                            """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
    
    # Display some movie statistics
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset Statistics")
    st.sidebar.text(f"Total Movies: {len(final_df)}")
    
    # Display some popular movies
    st.sidebar.markdown("### 🎥 Popular Movies")
    popular_movies = final_df.sample(5)  # Random sample since we don't have popularity in the final_df
    for _, row in popular_movies.iterrows():
        st.sidebar.markdown(f"- {row['title']}")

if __name__ == "__main__":
    main()

