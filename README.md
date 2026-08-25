### Job Recommendation System

**Author** - Parul Bhasin

#### Executive summary
We built a reproducible prototype that converts job descriptions and candidate profiles into semantic embeddings, uses those embeddings to produce ranked job recommendations, and evaluated the approach with an offline experiment. The prototype demonstrates that semantic (embedding-based) matching surfaces more relevant opportunities than simple keyword matching and provides a clear path to a pilot-ready recommendation service.

#### Rationale
Why should anyone care about this question?

Current keyword-based job matching often misses intent, synonyms, and implicit skills. Semantic matching reduces noisy keyword matches, surfaces better-fit jobs, and can increase candidate engagement (clicks and applies) and the quality of hires — improving both user experience and business hiring metrics.

#### Research Question
What are you trying to answer?

Can embedding-based semantic matching (optionally combined with interaction signals) produce more relevant job recommendations than a keyword or TF-IDF baseline, and can this approach be operationalized into a production-ready recommender that measurably increases candidate engagement?

#### Data Sources
What data will you use to answer you question?

**Job postings**: title, description, required skills, location, company metadata, posting date.

**Candidate profiles / resumes**: skills, experience, seniority, location preferences.

**Interaction logs** (historical): impressions, clicks, saves, applications (used for offline evaluation and later for training personalization).

**Canonical skill mappings** / taxonomy (when available) for normalization.


#### Methodology
What methods are you using to answer the question?

Text normalization and feature extraction (skills, seniority, location).

Sentence / document embeddings (e.g., Sentence-Transformers) to build job and user vectors.

Candidate→job retrieval using Cosine similarity on embeddings.

Baseline comparisons with TF-IDF / keyword matching.

Use classification models to evaluate the job matching.


#### Results
What did your research find?

The prototype produces sensible, semantically relevant job matches that go beyond exact keyword overlaps (e.g., matching by intent and skills).

Embedding-based retrieval reduced many false-negative matches that occurred in the keyword baseline and surfaced candidates for jobs that used different vocabulary for similar responsibilities.

Error analysis identified common pain points to address next: location handling and ambiguous job titles, the need for canonical skill normalization, and cold-start cases for new users or jobs.

An offline evaluation harness was created to compare approaches quantitatively and to support future A/B test hypotheses.


#### Next steps
What suggestions do you have for next steps?

### How this work powers future steps (concrete uses):

 1. Use the prototype embeddings and retrieval approach as the retrieval layer for a production API 
 2. Use the combined embeddings(user profile + user interactions) to train a ranker for more personalized recommendations. This will increase user engagement.


#### Outline of project

- `data/` – generated datasets such as `users.csv` and `user_interactions.csv`
- `Scripts/` - folder contains the scripts used to generate synthetic data.
- `job-recommendation.ipynb` – main notebook for data loading, cleaning, EDA, feature engineering, modeling, and recommendation generation
– `images/` - project-related visuals and outputs


### Main Workflow

1. Load and clean job postings and skills data.
2. Create a TF-IDF representation of cleaned job skills.
3. Build user profiles using their interaction history.
4. Compute similarity between a user’s skill input and job postings.
5. Recommend the most relevant job titles.

### Synthetic Data Generation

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

### Usage

#### Run the notebook

Start Jupyter Notebook and open `job-recommendation.ipynb`:

```bash
jupyter notebook
```

#### Use the recommendation function

The notebook includes a function named `recommend_job_title(...)` that accepts a skill string and returns recommended job titles using similarity scoring.

Example:

```python
recommend_job_title(
    "python, sql, data analysis, statistics, machine learning",
    top_n=5
)
```


##### Contact and Further Information

Author Email: parul.bhasin16@gmail.com

