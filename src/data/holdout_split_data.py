import json
import logging
from pathlib import Path

import pandas as pd

from configs.paths import PROJECT_ROOT, DataPathConfig
from configs.pipeline_config import SplitHoldoutConfig
from configs.pipeline_loader import load_split_holdout_config
from src.utils.validate_type import validate_type

logger = logging.getLogger(__name__)


class TimeBasedSplitter:
    """
    A class that implements dataset splitting based on a reference time column (default ref_col: "MJD")
    necessary to simulate a production dataset (holdout) and a training dataset.
    The split method returns the two dataframes and a dictionary with the split metadata.
    """

    def __init__(self, split_data_config: SplitHoldoutConfig | None = None) -> None:
        validate_type(split_data_config=(split_data_config, (SplitHoldoutConfig, type(None))))
        self.split_data_config = load_split_holdout_config() if split_data_config is None else split_data_config

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
        """ """
        validate_type(df=(df, pd.DataFrame))

        # Inizialize the metadata JSONs
        interim_metadata: dict[str, int | float | str] = {}
        holdout_metadata: dict[str, int | float | str] = {}

        # Define the reference column (time column)
        ref_col = self.split_data_config.ref_col

        if df.empty:
            raise ValueError("The dataset is empty!")

        # Check that the column is indeed in the dataset
        if self.split_data_config.ref_col not in df.columns:
            raise ValueError(f"Column '{self.split_data_config.ref_col}' not found in the dataset!")

        # Check that che fraction split holdout is in the range (0,1)
        if not (0 < self.split_data_config.holdout_split < 1):
            raise ValueError("The holdout fraction must be between (0,1)")

        # Sort the dataset by the temporal feature
        df_sorted = df.sort_values(by=ref_col, ascending=True)

        # Calculating the required number of records for the holdout dataset
        n_holdout = int(self.split_data_config.holdout_split * len(df_sorted))

        # Verify that the number is non zero
        if n_holdout <= 0:
            raise ValueError("Production dataset length is zero!")

        # Create the two dataset: holdout that simulate the production records and traning dataset
        df_train = df_sorted.iloc[:-n_holdout]
        df_prod = df_sorted.iloc[-n_holdout:]

        # I fill in the metadatas
        interim_metadata["num_records"] = len(df_sorted) - n_holdout
        holdout_metadata["num_records"] = n_holdout

        interim_metadata[f"train_{ref_col.lower()}_min"] = float(df_train[ref_col].min())
        interim_metadata[f"train_{ref_col.lower()}_max"] = float(df_train[ref_col].max())

        holdout_metadata[f"prod_{ref_col.lower()}_min"] = float(df_prod[ref_col].min())
        holdout_metadata[f"prod_{ref_col.lower()}_max"] = float(df_prod[ref_col].max())

        interim_metadata["split_method"] = f"time_based_{ref_col}"

        logger.info(f"Training dataset shape: {df_train.shape}")
        logger.info(f"Production dataset shape: {df_prod.shape}")

        return df_train, df_prod, interim_metadata, holdout_metadata


class SplitProductionSimulation:
    """
    A class that manages the entire process of splitting the dataset into training and production,
    logging the split metadata to MLflow and saving the two datasets in CSV format.
    """

    def __init__(
        self,
        data_path_config: DataPathConfig | None = None,
        split_config: SplitHoldoutConfig | None = None,
    ) -> None:
        validate_type(
            data_path_config=(data_path_config, (DataPathConfig, type(None))),
            split_config=(split_config, (SplitHoldoutConfig, type(None))),
        )
        self.data_path_config = DataPathConfig() if data_path_config is None else data_path_config
        self.splitter = TimeBasedSplitter(split_config)

    def execute(self) -> pd.DataFrame:
        """
        Execute the dataset splitting process, saving the training and production datasets along with their metadata.

        Returns:
            pd.DataFrame: The training dataset after the split.

        """
        df = self._load_dataset()
        df_train, df_prod, interim_metadata, holdout_metadata = self.splitter.split(df)

        try:
            interim_metadata["raw_path"] = f"/{self.data_path_config.raw_data_path.relative_to(PROJECT_ROOT)}"
            interim_metadata["training_path"] = (
                f"/{self.data_path_config.split_training_path.relative_to(PROJECT_ROOT)}"
            )
            holdout_metadata["production_path"] = (
                f"/{self.data_path_config.split_production_path.relative_to(PROJECT_ROOT)}"
            )
        except ValueError:
            interim_metadata["raw_path"] = f"{self.data_path_config.raw_data_path}"
            interim_metadata["training_path"] = f"{self.data_path_config.split_training_path}"
            holdout_metadata["production_path"] = f"{self.data_path_config.split_production_path}"

        self._save(df_train, df_prod, interim_metadata, holdout_metadata)

        self._save_daily_batches(
            df_prod,
        )

        return df_train

    def _load_dataset(self) -> pd.DataFrame:
        """
        Load the raw dataset from the specified path in the DataPathConfig.

        Raises:
            FileNotFoundError: If the raw dataset file does not exist.
            ValueError: If the raw dataset file is not in CSV format.

        Returns:
            pd.DataFrame: The loaded dataset as a pandas DataFrame.

        Raises:
            FileNotFoundError: If the raw dataset file does not exist.
            ValueError: If the raw dataset file is not in CSV format.
        """
        load_path = self.data_path_config.raw_data_path

        if not Path(load_path).exists():
            raise FileNotFoundError("Raw dataset file not found on disk.")

        if load_path.suffix.lower() != ".csv":
            raise ValueError(f"The raw dataset in {load_path}, must be in '.csv' format")

        return pd.read_csv(load_path)

    def _save(
        self, df_train: pd.DataFrame, df_prod: pd.DataFrame, interim_metadata: dict, holdout_metadata: dict
    ) -> None:
        """
        Save the training and production datasets along with their metadata to the specified paths in the
        DataPathConfig.

        Args:
            df_train (pd.DataFrame): The training dataset to be saved.
            df_prod (pd.DataFrame): The production dataset to be saved.
            interim_metadata (dict): Metadata for the training dataset.
            holdout_metadata (dict): Metadata for the production dataset.

        Raises:
            TypeError: If any of the provided arguments are not of the expected type.
        """
        validate_type(
            df_train=(df_train, pd.DataFrame),
            df_prod=(df_prod, pd.DataFrame),
            interim_metadata=(interim_metadata, dict),
            holdout_metadata=(holdout_metadata, dict),
        )

        train_path = self.data_path_config.split_training_path
        prod_path = self.data_path_config.split_production_path
        interim_metadata_path = self.data_path_config.split_interim_metadata_path
        prod_metadata_path = self.data_path_config.split_production_metadata_path

        train_path.parent.mkdir(parents=True, exist_ok=True)
        prod_path.parent.mkdir(parents=True, exist_ok=True)

        df_train.to_csv(train_path, index=False)
        df_prod.to_csv(prod_path, index=False)

        with open(interim_metadata_path, "w", encoding="utf-8") as file:
            json.dump(interim_metadata, file, indent=4, ensure_ascii=False)

        with open(prod_metadata_path, "w", encoding="utf-8") as file:
            json.dump(holdout_metadata, file, indent=4, ensure_ascii=False)

        try:
            display_train_path = train_path.relative_to(PROJECT_ROOT)
            display_prod_path = prod_path.relative_to(PROJECT_ROOT)
        except ValueError:
            display_train_path = train_path
            display_prod_path = prod_path

        logger.info(f"Training dataset saved in: {display_train_path}")
        logger.info(f"Production dataset saved in: {display_prod_path}")

    def _save_daily_batches(self, df_prod: pd.DataFrame) -> None:
        """
        Save the production dataset into daily batches based on the specified batch size.

        Args:
            df_prod (pd.DataFrame): The production dataset to be split into daily batches.

        Raises:
            TypeError: If df_prod is not a pandas DataFrame or batch_size is not an integer.
        """
        validate_type(
            df_prod=(df_prod, pd.DataFrame),
        )

        batch_size = self.splitter.split_data_config.daily_split_batch_size

        count_day = 0
        self.data_path_config.split_daily_batches_path.mkdir(parents=True, exist_ok=True)
        daily_file_name = []

        while len(df_prod) > count_day * batch_size:
            batch_day = df_prod.iloc[count_day * batch_size : (count_day + 1) * batch_size]
            daily_path = Path(self.data_path_config.split_daily_batches_path) / f"day_{str(count_day + 1)}.csv"
            batch_day.to_csv(daily_path, index=False)
            count_day += 1
            daily_file_name.append(f"{str(daily_path.relative_to(self.data_path_config.split_daily_batches_path))}")

        metadata: dict[str, int | Path | list[str]] = {}
        metadata["number_file"] = count_day
        metadata["number_datapoint_per_file"] = batch_size
        metadata["path_batch_files"] = daily_file_name

        with open(self.data_path_config.split_daily_batches_metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)
