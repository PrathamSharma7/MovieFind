import streamlit as st
import pickle


# Load data
movies = pickle.load(open('model/movies.pkl', 'rb'))
similarity = pickle.load(open('model/similarity.pkl', 'rb'))


# Recommendation function
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movies_list:
        recommended_movies.append(
            movies.iloc[i[0]].title
        )

    return recommended_movies


# Page config
st.set_page_config(
    page_title='MovieFind',
    page_icon='🎬',
    layout='centered'
)


# Custom CSS
st.markdown(
    """
    <style>

    .main {
        background-color: #0e1117;
    }

    h1 {
        text-align: center;
        color: white;
        font-size: 3rem;
    }

    p {
        text-align: center;
        color: #aaaaaa;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 12px;
        height: 3em;
        border: none;
        background-color: #262730;
        color: white;
        font-size: 16px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# Title
st.title("🎬 MovieFind")

st.markdown(
    "Minimalist AI Movie Recommendation System"
)


# Dropdown
selected_movie_name = st.selectbox(
    "Choose a movie",
    movies['title'].values
)


# Button
if st.button("Recommend"):

    recommendations = recommend(
        selected_movie_name
    )

    st.subheader("Recommended Movies")

    for movie in recommendations:
        st.write("•", movie)