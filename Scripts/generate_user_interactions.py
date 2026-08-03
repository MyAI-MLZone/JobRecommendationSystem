import argparse
import numpy as np
import pandas as pd

JOB_POSTINGS_FILE = 'linkedin_job_postings.csv'
JOB_SKILLS_FILE = 'job_skills.csv'
USER_INTERACTIONS_FILE = 'user_interactions.csv'

DEFAULT_MAX_SAMPLE_ROWS = 300_000
DEFAULT_NUM_USERS = 1000
DEFAULT_MIN_JOBS_PER_USER = 3
DEFAULT_MAX_JOBS_PER_USER = 8
DEFAULT_SEED = 42


def normalize_job_data(jobs: pd.DataFrame, skills: pd.DataFrame) -> pd.DataFrame:
    jobs = jobs.copy()
    skills = skills.copy()
    jobs['job_link'] = jobs['job_link'].astype(str).str.strip()
    skills['job_link'] = skills['job_link'].astype(str).str.strip()
    merged = jobs.merge(skills, on='job_link', how='inner')
    merged = merged[merged['job_skills'].notna() & merged['job_title'].notna() & merged['job_location'].notna()].copy()
    if 'job_summary' in merged.columns:
        merged = merged[merged['job_summary'].notna()].copy()
    merged['job_skills'] = merged['job_skills'].astype(str).str.strip()
    merged = merged[merged['job_skills'] != '']
    merged['first_seen'] = pd.to_datetime(merged['first_seen'], errors='coerce')
    merged['skills_list'] = merged['job_skills'].apply(lambda s: [t.strip() for t in str(s).split(',') if t.strip()])
    merged = merged.reset_index(drop=True)
    return merged


def normalize_sampled_jobs(sampled_jobs: pd.DataFrame) -> pd.DataFrame:
    sampled = sampled_jobs.copy()
    if 'job_link' not in sampled.columns or 'job_skills' not in sampled.columns:
        raise ValueError('Input sampled jobs CSV must contain at least job_link and job_skills columns.')
    sampled['job_link'] = sampled['job_link'].astype(str).str.strip()
    sampled['job_title'] = sampled['job_title'].astype(str).str.strip()
    sampled['job_location'] = sampled['job_location'].astype(str).str.strip()
    sampled['job_skills'] = sampled['job_skills'].astype(str).str.strip()
    sampled = sampled[sampled['job_skills'].notna() & sampled['job_title'].notna() & sampled['job_location'].notna()].copy()
    sampled = sampled[sampled['job_skills'] != '']
    sampled['first_seen'] = pd.to_datetime(sampled.get('first_seen', ''), errors='coerce')
    sampled['skills_list'] = sampled['job_skills'].apply(lambda s: [t.strip() for t in str(s).split(',') if t.strip()])
    sampled = sampled.reset_index(drop=True)
    return sampled


def sample_job_postings(merged: pd.DataFrame, max_rows: int = DEFAULT_MAX_SAMPLE_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    if len(merged) <= max_rows:
        return merged.reset_index(drop=True)
    return merged.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def generate_interactions_from_df(
    df_sampled: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    output_path: str = USER_INTERACTIONS_FILE,
    num_users: int = DEFAULT_NUM_USERS,
    min_jobs_per_user: int = DEFAULT_MIN_JOBS_PER_USER,
    max_jobs_per_user: int = DEFAULT_MAX_JOBS_PER_USER,
    max_sample_rows: int = DEFAULT_MAX_SAMPLE_ROWS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    normalized_jobs = normalize_sampled_jobs(df_sampled)
    sampled_jobs = sample_job_postings(normalized_jobs, max_rows=max_sample_rows, seed=seed)

    if users_df is not None:
        users_df = users_df.copy().reset_index(drop=True)
        if 'user_id' not in users_df.columns:
            raise ValueError('users_df must contain a user_id column.')
        interactions_df = build_synthetic_interactions(
            sampled_jobs,
            users_df=users_df,
            min_jobs_per_user=min_jobs_per_user,
            max_jobs_per_user=max_jobs_per_user,
            seed=seed,
        )
    else:
        interactions_df = build_synthetic_interactions(
            sampled_jobs,
            num_users=num_users,
            min_jobs_per_user=min_jobs_per_user,
            max_jobs_per_user=max_jobs_per_user,
            seed=seed,
        )

    interactions_df.to_csv(output_path, index=False)
    return interactions_df


def build_synthetic_interactions(
    merged: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    num_users: int = DEFAULT_NUM_USERS,
    min_jobs_per_user: int = DEFAULT_MIN_JOBS_PER_USER,
    max_jobs_per_user: int = DEFAULT_MAX_JOBS_PER_USER,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    n_rows = len(merged)
    indices = np.arange(n_rows)

    if users_df is not None:
        user_records = users_df.copy().reset_index(drop=True)
        if 'user_id' not in user_records.columns:
            raise ValueError('users_df must contain a user_id column.')
        if 'n_interactions' in user_records.columns:
            user_records['n_interactions'] = pd.to_numeric(user_records['n_interactions'], errors='coerce').fillna(0).astype(int)
    else:
        user_records = pd.DataFrame({
            'user_id': [f'user_{i + 1:04d}' for i in range(num_users)],
            'n_interactions': [None] * num_users,
        })

    for _, user_row in user_records.iterrows():
        user_id = str(user_row['user_id'])
        if users_df is not None and 'n_interactions' in user_row and pd.notna(user_row['n_interactions']):
            num_interactions = int(user_row['n_interactions'])
        else:
            num_interactions = int(rng.integers(min_jobs_per_user, max_jobs_per_user + 1))

        replace = num_interactions > n_rows
        chosen = rng.choice(indices, size=num_interactions, replace=replace)
        subset = merged.iloc[chosen]

        for _, row in subset.iterrows():
            rows.append({
                'user_id': user_id,
                'job_link': row['job_link'],
                'job_title': row['job_title'],
                'job_location': row['job_location'],
                'first_seen': row['first_seen'].isoformat() if pd.notna(row['first_seen']) else '',
            })

    interactions_df = pd.DataFrame(rows)
    return interactions_df


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate synthetic user interactions from job postings or sampled job data.'
    )
    parser.add_argument('--input-csv', type=str, default=None,
                        help='Optional pre-sampled jobs CSV containing job_link, job_title, job_location, and job_skills.')
    parser.add_argument('--output', type=str, default=USER_INTERACTIONS_FILE,
                        help='Path to the generated user interactions CSV file.')
    parser.add_argument('--num-users', type=int, default=DEFAULT_NUM_USERS,
                        help='Number of synthetic users to generate.')
    parser.add_argument('--min-jobs-per-user', type=int, default=DEFAULT_MIN_JOBS_PER_USER,
                        help='Minimum number of job interactions per user.')
    parser.add_argument('--max-jobs-per-user', type=int, default=DEFAULT_MAX_JOBS_PER_USER,
                        help='Maximum number of job interactions per user.')
    parser.add_argument('--max-sample-rows', type=int, default=DEFAULT_MAX_SAMPLE_ROWS,
                        help='Maximum number of job postings to sample from the cleaned data.')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help='Random seed for interaction generation and sampling.')
    return parser.parse_args()


def load_jobs(input_csv: str | None = None) -> pd.DataFrame:
    if input_csv:
        sampled_jobs = pd.read_csv(input_csv, dtype=str, quotechar='"')
        return normalize_sampled_jobs(sampled_jobs)
    jobs = pd.read_csv(JOB_POSTINGS_FILE, dtype=str, quotechar='"')
    skills = pd.read_csv(JOB_SKILLS_FILE, dtype=str, quotechar='"')
    return normalize_job_data(jobs, skills)


def main():
    args = parse_args()
    merged = load_jobs(args.input_csv)
    sampled_jobs = sample_job_postings(merged, max_rows=args.max_sample_rows, seed=args.seed)
    if args.input_csv:
        print(f'Loaded sampled job postings from {args.input_csv} with {merged.shape[0]} rows.')
    else:
        print(f'Loaded and cleaned {merged.shape[0]} job postings.')
    print(f'Sampled job postings: {sampled_jobs.shape[0]} rows')
    interactions_df = build_synthetic_interactions(
        sampled_jobs,
        num_users=args.num_users,
        min_jobs_per_user=args.min_jobs_per_user,
        max_jobs_per_user=args.max_jobs_per_user,
        seed=args.seed,
    )
    interactions_df.to_csv(args.output, index=False)
    print(f'Generated {args.output} with shape {interactions_df.shape}')


if __name__ == '__main__':
    main()
