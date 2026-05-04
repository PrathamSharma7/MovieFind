import pandas as pd
import ast
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load datasets
movies = pd.read_csv('data/tmdb_5000_movies.csv')
credits = pd.read_csv('data/tmdb_5000_credits.csv')

# Merge datasets
movies = movies.merge(credits, on='title')

# Select important columns
movies = movies[[
    'movie_id',
    'title',
    'overview',
    'genres',
    'keywords',
    'cast',
    'crew'
]]

# Remove missing values
movies.dropna(inplace=True)


# Convert stringified lists into normal lists
def convert(text):
    result = []

    for item in ast.literal_eval(text):
        result.append(item['name'])

    return result


movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)


# Fetch top 3 cast members
def convert_cast(text):
    result = []
    counter = 0

    for item in ast.literal_eval(text):
        if counter < 3:
            result.append(item['name'])
            counter += 1
        else:
            break

    return result


movies['cast'] = movies['cast'].apply(convert_cast)


# Fetch director name
def fetch_director(text):
    result = []

    for item in ast.literal_eval(text):
        if item['job'] == 'Director':
            result.append(item['name'])

    return result


movies['crew'] = movies['crew'].apply(fetch_director)

# Convert overview into list
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Remove spaces between words
movies['genres'] = movies['genres'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['keywords'] = movies['keywords'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['cast'] = movies['cast'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['crew'] = movies['crew'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

# Create tags column
movies['tags'] = (
    movies['overview'] +
    movies['genres'] +
    movies['keywords'] +
    movies['cast'] +
    movies['crew']
)

# Final dataframe
new_df = movies[['movie_id', 'title', 'tags']]

# Convert list to string
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))

# Convert to lowercase
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

# Vectorization
cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(new_df['tags']).toarray()

# Similarity matrix
similarity = cosine_similarity(vectors)

# Save files
pickle.dump(
    new_df,
    open('model/movies.pkl', 'wb')
)

pickle.dump(
    similarity,
    open('model/similarity.pkl', 'wb')
)

print("MovieFind model built successfully.")