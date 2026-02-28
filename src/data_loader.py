# Data loader

import os
import pandas as pd


class PCLDataLoader:
    """Load and split the PCL dataset for binary classification."""

    def __init__(self, data_dir="data/task_data"):
        """Initialise the loader with the path to the data directory.
        """
        self.data_dir = data_dir
        self.df = None
        self.train_df = None
        self.dev_df = None

    def load(self):
        """Load the full PCL dataset and assign binary labels.

        Creates a binary label column where original labels 0-1 map to
        0 (No PCL) and 2-4 map to 1 (PCL).

        Returns:
            DataFrame with columns: par_id, art_id, keyword, country,
            text, orig_label, label.
        """
        path = os.path.join(self.data_dir, "dontpatronizeme_pcl.tsv")
        self.df = pd.read_csv(
            path,
            sep="\t",
            skiprows=4,
            header=None,
            names=["par_id", "art_id", "keyword", "country", "text", "orig_label"],
        )
        self.df["label"] = (self.df["orig_label"] >= 2).astype(int)
        return self.df

    def load_splits(self):
        """Split the dataset into official train and dev sets.

        Returns:
            Tuple of (train_df, dev_df).
        """
        if self.df is None:
            self.load()

        # Load split files
        train_path = os.path.join(self.data_dir, "train_semeval_parids-labels.csv")
        dev_path = os.path.join(self.data_dir, "dev_semeval_parids-labels.csv")

        train_ids = pd.read_csv(train_path)
        dev_ids = pd.read_csv(dev_path)

        # Create boolean masks
        train_mask = self.df["par_id"].isin(train_ids["par_id"])
        dev_mask = self.df["par_id"].isin(dev_ids["par_id"])

        # Apply masks
        self.train_df = self.df[train_mask].reset_index(drop=True)
        self.dev_df = self.df[dev_mask].reset_index(drop=True)


        return self.train_df, self.dev_df


if __name__ == "__main__":
    loader = PCLDataLoader()
    df = loader.load()
    print(f"Full dataset: {df.shape}")
    print(f"\nLabel distribution:\n{df['label'].value_counts()}\n")

    train_df, dev_df = loader.load_splits()
    print(f"Train: {train_df.shape}")
    print(f"Dev:   {dev_df.shape}")