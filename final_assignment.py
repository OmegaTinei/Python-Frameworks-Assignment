import pandas as pd
import sys
import matplotlib.pyplot as plt
from collections import Counter
import re
import streamlit as st

# Define the URL for the CORD-19 metadata.csv file.
# Note: The CORD-19 dataset has been updated over time.
# The URL below is the correct one for the Kaggle dataset.
file_url = "C:/Users/Omega/Desktop/PLP Assignments/PLPPython/Python-week-8/metadata.csv"

def main():
    """
    Loads, cleans, analyzes, and visualizes data from the CORD-19
    metadata CSV file.
    """
    print("--- Part 1: Data Loading and Basic Exploration ---")
    print("Attempting to load data...")
    
    try:
        # Assuming the user has downloaded the 'metadata.csv' file to the local directory.
        file_path = 'metadata.csv' 
        df = pd.read_csv(file_path, low_memory=False)
        
        print("\nData loaded successfully.")
        
        # Check the DataFrame dimensions (rows, columns)
        print("\n--- DataFrame Dimensions ---")
        print(f"Number of rows: {df.shape[0]}")
        print(f"Number of columns: {df.shape[1]}")
        
        # Examine the first few rows to get a feel for the data.
        print("\n--- First 5 rows of the DataFrame ---")
        print(df.head())
        
        # Print the data structure, including column names,
        # number of non-null values, and data types.
        print("\n--- Data Structure and Info ---")
        df.info(verbose=True, show_counts=True)
        
        # Check for missing values in each column
        print("\n--- Missing Values Count per Column ---")
        print(df.isnull().sum())
        
        # You can also get a statistical summary for numerical columns.
        print("\n--- Statistical Summary of Numerical Columns ---")
        print(df.describe())

        # --- Part 2: Data Cleaning and Preparation ---
        print("\n--- Part 2: Data Cleaning and Preparation ---")
        
        # Handle missing data: drop rows where 'abstract' is missing
        print("\nHandling missing values...")
        df_cleaned = df.dropna(subset=['abstract', 'publish_time', 'journal'])
        print(f"Original shape: {df.shape}, Cleaned shape: {df_cleaned.shape}")
        
        # Prepare data for analysis: Convert date column to datetime
        print("\nConverting 'publish_time' to datetime format...")
        df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')
        
        # Extract the year from the publication date
        print("Extracting publication year...")
        df_cleaned['publish_year'] = df_cleaned['publish_time'].dt.year
        
        # Create a new column for abstract word count
        print("Calculating abstract word count...")
        df_cleaned['abstract_word_count'] = df_cleaned['abstract'].apply(lambda x: len(str(x).split()))

        print("\nCleaned and prepared DataFrame info:")
        df_cleaned.info()
        
        # --- Part 3: Data Analysis and Visualization ---
        print("\n--- Part 3: Data Analysis and Visualization ---")

        # Basic Analysis
        print("\nPerforming basic analysis...")
        
        # Count papers by publication year
        papers_by_year = df_cleaned['publish_year'].value_counts().sort_index()
        print("\nPapers by publication year:\n", papers_by_year)
        
        # Identify top journals
        top_journals = df_cleaned['journal'].value_counts().head(10)
        print("\nTop 10 publishing journals:\n", top_journals)
        
        # Find most frequent words in titles
        all_titles = ' '.join(df_cleaned['title'].dropna().str.lower().tolist())
        words = re.findall(r'\b\w+\b', all_titles)
        word_counts = Counter(words)
        common_words = word_counts.most_common(20)
        print("\n20 most common words in titles:\n", common_words)

        # Create Visualizations
        print("\nGenerating visualizations...")
        
        # Plot number of publications over time
        plt.figure(figsize=(10, 6))
        papers_by_year.plot(kind='line', marker='o')
        plt.title('Number of Publications Over Time')
        plt.xlabel('Publication Year')
        plt.ylabel('Number of Papers')
        plt.grid(True)
        plt.show()
        
        # Create a bar chart of top publishing journals
        plt.figure(figsize=(12, 8))
        top_journals.sort_values().plot(kind='barh')
        plt.title('Top 10 Publishing Journals')
        plt.xlabel('Number of Papers')
        plt.ylabel('Journal')
        plt.tight_layout()
        plt.show()
        
        # Plot distribution of paper counts by source
        source_counts = df_cleaned['source_x'].value_counts()
        plt.figure(figsize=(8, 8))
        plt.pie(source_counts, labels=source_counts.index, autopct='%1.1f%%', startangle=140)
        plt.title('Distribution of Paper Counts by Source')
        plt.ylabel('')
        plt.show()

        print("\nData analysis and visualization complete.")

        # --- Part 4: Streamlit Application ---
        print("\n--- Part 4: Streamlit Application ---")
        
        st.title("CORD-19 Data Explorer")
        st.write("A simple, interactive exploration of the COVID-19 research dataset.")
        
        # Add interactive widgets
        min_year = int(df_cleaned['publish_year'].min())
        max_year = int(df_cleaned['publish_year'].max())
        
        year_range = st.slider(
            "Select Year Range for Analysis", 
            min_value=min_year, 
            max_value=max_year, 
            value=(2020, 2021)
        )

        st.subheader(f"Papers published between {year_range[0]} and {year_range[1]}")
        
        # Filter the DataFrame based on the selected year range
        df_filtered = df_cleaned[(df_cleaned['publish_year'] >= year_range[0]) & (df_cleaned['publish_year'] <= year_range[1])]
        
        # Display a sample of the data
        st.write("Sample of the filtered data:")
        st.dataframe(df_filtered.sample(min(10, len(df_filtered))))

        # Display visualizations in the app
        # Plot publications over time for the filtered data
        st.subheader("Number of Publications Over Time")
        papers_by_year_filtered = df_filtered['publish_year'].value_counts().sort_index()
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        papers_by_year_filtered.plot(kind='line', marker='o', ax=ax1)
        ax1.set_xlabel('Publication Year')
        ax1.set_ylabel('Number of Papers')
        ax1.grid(True)
        st.pyplot(fig1)

        # Bar chart of top journals for the filtered data
        st.subheader("Top 10 Publishing Journals")
        top_journals_filtered = df_filtered['journal'].value_counts().head(10)
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        top_journals_filtered.sort_values().plot(kind='barh', ax=ax2)
        ax2.set_xlabel('Number of Papers')
        ax2.set_ylabel('Journal')
        st.pyplot(fig2)
        
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please ensure the file has been downloaded and is in the correct directory.")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()