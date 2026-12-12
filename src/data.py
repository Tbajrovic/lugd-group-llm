"""Loading, cleaning and splitting MovieLens 1M.

The raw files use '::' as separator and latin-1 encoding:
    ratings.dat  UserID::MovieID::Rating::Timestamp
    movies.dat   MovieID::Title::Genres   (genres separated by '|')
    users.dat    UserID::Gender::Age::Occupation::Zip-code
"""
import io
import os
import re
import zipfile
import urllib.request

import numpy as np
import pandas as pd

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

AGE_LABELS = {1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44",
              45: "45-49", 50: "50-55", 56: "56+"}


def download_ml1m(data_dir="data"):
    """Download and unzip ml-1m into data_dir (skipped if already there)."""
    target = os.path.join(data_dir, "ml-1m")
    if os.path.exists(os.path.join(target, "ratings.dat")):
        return target
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    if not os.path.exists(zip_path):
        print("Downloading", ML1M_URL)
        urllib.request.urlretrieve(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    return target


def _read_dat(path, names):
    with open(path, encoding="latin-1") as f:
        rows = [line.rstrip("\n").split("::") for line in f if line.strip()]
    return pd.DataFrame(rows, columns=names)


def load_raw(ml_dir):
    ratings = _read_dat(os.path.join(ml_dir, "ratings.dat"),
                        ["user_id", "item_id", "rating", "timestamp"])
    movies = _read_dat(os.path.join(ml_dir, "movies.dat"),
                       ["item_id", "title", "genres"])
    users = _read_dat(os.path.join(ml_dir, "users.dat"),
                      ["user_id", "gender", "age", "occupation", "zip"])
    for c in ["user_id", "item_id", "rating", "timestamp"]:
        ratings[c] = pd.to_numeric(ratings[c], errors="coerce")
    movies["item_id"] = pd.to_numeric(movies["item_id"], errors="coerce")
    for c in ["user_id", "age", "occupation"]:
        users[c] = pd.to_numeric(users[c], errors="coerce")
    return ratings, movies, users


def normalise_title(raw_title):
    """'Matrix, The (1999)' -> ('The Matrix', 1999).

    MovieLens moves leading articles to the end of the title. For the LLM
    prompt we want the natural form, so we move the article back and pull
    the release year out into its own column.
    """
    t = raw_title.strip()
    year = None
    m = re.search(r"\((\d{4})\)\s*$", t)
    if m:
        year = int(m.group(1))
        t = t[: m.start()].strip()
    # alternative titles in brackets, e.g. 'Shanghai Triad (Yao a yao yao dao waipo qiao)'
    alt = ""
    m2 = re.search(r"(\s\(.*\))$", t)
    if m2:
        alt = m2.group(1)
        t = t[: m2.start()].strip()
    m3 = re.match(r"^(.*), (The|A|An|Les|La|Le|L'|Il|Das|Der|Die|El)$", t)
    if m3:
        art = m3.group(2)
        t = f"{art}{'' if art.endswith(chr(39)) else ' '}{m3.group(1)}"
    return t + alt, year


def clean(ratings, movies, users, min_item_ratings=10, verbose=True):
    """Cleaning steps. Returns cleaned tables and a log of what changed."""
    log = {}
    n0 = len(ratings)
    log["raw_ratings"] = n0

    # 1) drop unparsable rows / missing values
    ratings = ratings.dropna()
    log["dropped_missing"] = n0 - len(ratings)

    # 2) ratings must be integers 1..5
    ok = ratings["rating"].between(1, 5)
    log["dropped_invalid_rating"] = int((~ok).sum())
    ratings = ratings[ok]

    # 3) duplicate (user, item) pairs: keep the latest rating
    before = len(ratings)
    ratings = (ratings.sort_values("timestamp")
                      .drop_duplicates(["user_id", "item_id"], keep="last"))
    log["dropped_duplicates"] = before - len(ratings)

    # 4) ratings must point to known users and movies
    before = len(ratings)
    ratings = ratings[ratings["item_id"].isin(movies["item_id"])
                      & ratings["user_id"].isin(users["user_id"])]
    log["dropped_unknown_ids"] = before - len(ratings)

    # 5) remove rarely rated movies (too little signal for MF and for Pearson)
    cnt = ratings.groupby("item_id").size()
    keep_items = cnt[cnt >= min_item_ratings].index
    log["movies_with_ratings"] = int(cnt.size)
    log["movies_removed_sparse"] = int((cnt < min_item_ratings).sum())
    before = len(ratings)
    ratings = ratings[ratings["item_id"].isin(keep_items)]
    log["ratings_removed_sparse_movies"] = before - len(ratings)

    # 6) every user must still have >= 20 ratings (ML-1M guarantees this before step 5)
    ucnt = ratings.groupby("user_id").size()
    keep_users = ucnt[ucnt >= 20].index
    log["users_removed"] = int((ucnt < 20).sum())
    ratings = ratings[ratings["user_id"].isin(keep_users)].copy()

    # movie metadata: normalised title, year, genre list
    movies = movies[movies["item_id"].isin(ratings["item_id"].unique())].copy()
    parsed = movies["title"].apply(normalise_title)
    movies["clean_title"] = parsed.str[0]
    movies["year"] = parsed.str[1]
    movies["genre_list"] = movies["genres"].str.split("|")
    users = users[users["user_id"].isin(ratings["user_id"].unique())].copy()
    users["age_group"] = users["age"].map(AGE_LABELS)

    ratings["rating"] = ratings["rating"].astype(np.int8)
    ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")
    log["final_ratings"] = len(ratings)
    log["final_users"] = ratings["user_id"].nunique()
    log["final_movies"] = ratings["item_id"].nunique()
    if verbose:
        for k, v in log.items():
            print(f"{k:32s} {v}")
    return ratings.reset_index(drop=True), movies.reset_index(drop=True), users.reset_index(drop=True), log


def split_per_user(ratings, val_frac=0.1, test_frac=0.2, seed=42):
    """Random per-user split into train / validation / test.

    Splitting inside each user (instead of over all ratings) guarantees that
    every user appears in all three parts, which we need because every user
    can end up in a group and needs both predictions and held-out ratings.
    """
    rng = np.random.default_rng(seed)
    parts = np.empty(len(ratings), dtype=object)
    for _, idx in ratings.groupby("user_id").indices.items():
        idx = rng.permutation(idx)
        n = len(idx)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        parts[idx[:n_test]] = "test"
        parts[idx[n_test:n_test + n_val]] = "val"
        parts[idx[n_test + n_val:]] = "train"
    ratings = ratings.copy()
    ratings["split"] = parts
    return (ratings[ratings.split == "train"].drop(columns="split"),
            ratings[ratings.split == "val"].drop(columns="split"),
            ratings[ratings.split == "test"].drop(columns="split"))


class Index:
    """Maps raw user/movie ids to contiguous matrix indices."""

    def __init__(self, ratings):
        self.users = np.sort(ratings["user_id"].unique())
        self.items = np.sort(ratings["item_id"].unique())
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.m2i = {m: i for i, m in enumerate(self.items)}

    def encode(self, df):
        return (df["user_id"].map(self.u2i).to_numpy(),
                df["item_id"].map(self.m2i).to_numpy(),
                df["rating"].to_numpy(dtype=np.float32))
