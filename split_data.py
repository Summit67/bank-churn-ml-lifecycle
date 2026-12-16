"""Shared split for exploration and subsequent model training."""
from sklearn.model_selection import train_test_split


def split_data(df):
    train, remaining = train_test_split(
        df, test_size=0.30, stratify=df["Exited"], random_state=42
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, stratify=remaining["Exited"], random_state=42
    )
    return train, validation, test
