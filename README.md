# Job Recommendation System

This repository contains a job recommendation system project that combines job-posting data, synthetic user profiles, and user interaction data to build and explore recommendation approaches. The workflow is implemented in a Jupyter notebook and supported by Python scripts that generate synthetic users and interactions from job postings.

## Overview

The project demonstrates how to:

- clean and preprocess job posting data
- create synthetic user profiles from job interactions
- generate user-to-job interaction records
- build a content-based recommendation model using TF-IDF and cosine similarity
- recommend job titles based on user-provided skill descriptions

## Project Structure

- `job-recommendation.ipynb` – main notebook for data loading, cleaning, EDA, feature engineering, modeling, and recommendation generation
- `Scripts/generate_users.py` – generates synthetic user profiles from job postings
- `Scripts/generate_user_interactions.py` – generates synthetic user interaction data
- `data/` – generated datasets such as `users.csv` and `user_interactions.csv`
- `images/` – project-related visuals and outputs
- `metadata/` – supporting metadata files

## Main Workflow

1. Load and clean job postings and skills data.
2. Create a TF-IDF representation of cleaned job skills.
3. Build user profiles using their interaction history.
4. Compute similarity between a user’s skill input and job postings.
5. Recommend the most relevant job titles.

## Synthetic Data Generation

The repository includes helper scripts for creating realistic synthetic datasets:

- `Scripts/generate_users.py` creates user records with:
  - number of interactions
  - top skills
  - preferred job titles
  - most common location

- `Scripts/generate_user_interactions.py` creates interaction rows with:
  - `user_id`
  - `job_link`
  - `job_title`
  - `job_location`
  - `first_seen`

Example commands:

```bash
python3 Scripts/generate_users.py --num-users 1000 --output data/users.csv
python3 Scripts/generate_user_interactions.py --num-users 1000 --output data/user_interactions.csv
```

## Requirements

Install the required Python packages before running the notebook or scripts:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Usage

### Run the notebook

Start Jupyter Notebook and open `job-recommendation-fmodified.ipynb`:

```bash
jupyter notebook
```

### Use the recommendation function

The notebook includes a function named `recommend_job_title(...)` that accepts a skill string and returns recommended job titles using similarity scoring.

Example:

```python
recommend_job_title(
    "python, sql, data analysis, statistics, machine learning",
    top_n=5
)
```

## Notes

- The project uses a content-based recommendation approach driven by skills text and job metadata.
- The data used in the notebook is based on sampled job listings and synthetic user behavior, making it suitable for prototyping and experimentation.
- The repository is designed as a capstone-style project and can be extended to support collaborative filtering, ranking models, or deployment as a web application.
