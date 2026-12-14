import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from configs.paths import DataPathConfig
from configs.pipeline_config import SplitHoldoutConfig
from src.data.holdout_split_data import SplitProductionSimulation, TimeBasedSplitter


@pytest.fixture
def dummy_dataset():
    """
    Dummy dataset fixture for testing.
    """
    return pd.DataFrame(
        {
            "feature_1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "feature_2": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            "class": [0, 1, 2, 1, 2, 1, 0, 0, 2, 1],
            "MJD": [1.0, 1.3, 1.1, 1.5, 1.4, 1.7, 1.8, 1.10, 1.12, 1.19],
        }
    )


@pytest.fixture
def split_holdout_config():
    return SplitHoldoutConfig(daily_split_batch_size=3, holdout_split=0.5, ref_col="MJD")


class TestTimeBasedSplitterInit:
    def test_split_holdout_config_init_raises_typeerror(self):
        """
        Test that initializing TimeBasedSplitter with an invalid type for split_data_config raises a TypeError.
        """
        with pytest.raises(TypeError):
            TimeBasedSplitter(split_data_config="unknown_type")

    def test_init_without_config_uses_default_loader(self, monkeypatch, split_holdout_config):
        """
        Test that initializing TimeBasedSplitter without providing a SplitHoldoutConfig uses the default configuration.
        """
        monkeypatch.setattr(
            "src.data.holdout_split_data.load_split_holdout_config",
            lambda: split_holdout_config,
        )
        splitter = TimeBasedSplitter()

        assert isinstance(splitter.split_data_config, SplitHoldoutConfig)
        assert splitter.split_data_config is split_holdout_config

    def test_init_with_valid_config(self, split_holdout_config):
        """
        Test that initializing TimeBasedSplitter with a valid SplitHoldoutConfig works correctly.
        """
        splitter = TimeBasedSplitter(split_holdout_config)

        assert isinstance(splitter.split_data_config, SplitHoldoutConfig)
        assert splitter.split_data_config is split_holdout_config


class TestTimeBasedSplitterSplit:
    def test_split_invalid_df_type_raises_typeerror(self, split_holdout_config):
        """
        Test that splitting with an invalid DataFrame type raises a TypeError.
        """
        with pytest.raises(TypeError):
            TimeBasedSplitter(split_holdout_config).split(df=123)

    def test_empty_dataset_raises_valueerror(self, split_holdout_config):
        """
        Test that splitting an empty dataset raises a ValueError.
        """
        with pytest.raises(ValueError, match="The dataset is empty"):
            TimeBasedSplitter(split_holdout_config).split(df=pd.DataFrame(columns=["MJD", "feature_1"]))

    def test_incorrect_reference_column_raises_valueerror(self, split_holdout_config, dummy_dataset):
        """
        Test that splitting with an incorrect reference column raises a ValueError.
        """
        split_holdout_config_err = replace(split_holdout_config, ref_col="err_col")
        with pytest.raises(ValueError, match="Column 'err_col' not found in the dataset"):
            TimeBasedSplitter(split_holdout_config_err).split(df=dummy_dataset)

    @pytest.mark.parametrize("bad_value", [0.0, 1.0, 1.1, -0.1])
    def test_fraction_out_of_range_raises_valueerror(self, bad_value, split_holdout_config, dummy_dataset):
        """
        Test that splitting with a holdout fraction outside the range (0,1) raises a ValueError.
        """
        split_holdout_config_err = replace(split_holdout_config, holdout_split=bad_value)
        with pytest.raises(ValueError, match="The holdout fraction must be between"):
            TimeBasedSplitter(split_holdout_config_err).split(df=dummy_dataset)

    def test_zero_length_holdout_raises_valueerror(self, split_holdout_config, dummy_dataset):
        """
        Test that splitting with a zero-length holdout raises a ValueError.
        """
        split_holdout_config_err = replace(split_holdout_config, holdout_split=0.01)
        with pytest.raises(ValueError, match="Production dataset length is zero"):
            TimeBasedSplitter(split_holdout_config_err).split(df=dummy_dataset)

    def test_success_split(self, split_holdout_config, dummy_dataset):
        """
        Test successful split of the dataset.
        """
        train_dataset, production_dataset, train_metadata, production_metadata = TimeBasedSplitter(
            split_holdout_config
        ).split(df=dummy_dataset)

        assert not train_dataset.empty and not production_dataset.empty

        assert len(train_dataset) + len(production_dataset) == len(dummy_dataset)
        assert len(production_dataset) == int(len(dummy_dataset) * split_holdout_config.holdout_split)

        assert train_dataset["MJD"].iloc[-1] <= production_dataset["MJD"].iloc[0]
        assert dummy_dataset.columns.equals(train_dataset.columns) and dummy_dataset.columns.equals(
            production_dataset.columns
        )

        assert train_dataset["MJD"].is_monotonic_increasing
        assert production_dataset["MJD"].is_monotonic_increasing

        assert set(train_dataset.index).isdisjoint(set(production_dataset.index))

        assert train_metadata["train_mjd_max"] <= production_metadata["prod_mjd_min"]

        assert train_metadata["num_records"] == len(train_dataset)
        assert train_metadata["train_mjd_max"] == train_dataset["MJD"].max()
        assert train_metadata["train_mjd_min"] == train_dataset["MJD"].min()
        assert train_metadata["train_mjd_min"] == dummy_dataset["MJD"].min()
        assert train_metadata["split_method"] == f"time_based_{split_holdout_config.ref_col}"

        assert production_metadata["num_records"] == len(production_dataset)
        assert production_metadata["prod_mjd_max"] == production_dataset["MJD"].max()
        assert production_metadata["prod_mjd_min"] == production_dataset["MJD"].min()
        assert production_metadata["prod_mjd_max"] == dummy_dataset["MJD"].max()


class TestSplitProductionSimulationInit:
    @pytest.mark.parametrize(
        "param_name, bad_value",
        [
            ("data_path_config", 123),
            ("split_config", "unknown_type"),
        ],
    )
    def test_split_prod_init_raises_typeerror(self, param_name, bad_value):
        """
        Test that initializing SplitProductionSimulation with incorrect types raises TypeError.
        """
        kwargs = {
            "data_path_config": MagicMock(spec=DataPathConfig),
            "split_config": MagicMock(spec=SplitHoldoutConfig),
        }

        kwargs[param_name] = bad_value

        with pytest.raises(TypeError):
            SplitProductionSimulation(**kwargs)

    def test_init_without_configs_uses_default_loader(self, monkeypatch, split_holdout_config):
        """
        Test that initializing SplitProductionSimulation without configs uses the default loader.
        """
        monkeypatch.setattr(
            "src.data.holdout_split_data.load_split_holdout_config",
            lambda: split_holdout_config,
        )

        prod_sim = SplitProductionSimulation()

        assert isinstance(prod_sim.data_path_config, DataPathConfig)
        assert isinstance(prod_sim.splitter, TimeBasedSplitter)
        assert isinstance(prod_sim.splitter.split_data_config, SplitHoldoutConfig)
        assert prod_sim.splitter.split_data_config is split_holdout_config

    def test_success_init(self, split_holdout_config):
        """
        Test that initializing SplitProductionSimulation with valid configs works correctly.
        """
        data_path = MagicMock(spec=DataPathConfig)

        prod_sim = SplitProductionSimulation(data_path, split_holdout_config)

        assert isinstance(prod_sim.data_path_config, DataPathConfig)
        assert isinstance(prod_sim.splitter, TimeBasedSplitter)
        assert isinstance(prod_sim.splitter.split_data_config, SplitHoldoutConfig)
        assert prod_sim.splitter.split_data_config is split_holdout_config
        assert prod_sim.data_path_config is data_path


class TestSplitProductionSimulationLoadDataset:
    def test_raw_path_filenotfounderror(self, tmp_path, split_holdout_config):
        """
        Test that loading a non-existent file raises a FileNotFoundError.
        """
        path = tmp_path / "raw_data.csv"
        data_path = DataPathConfig(raw_data_path=path)

        prod_splitter = SplitProductionSimulation(data_path, split_holdout_config)

        with pytest.raises(FileNotFoundError, match="Raw dataset file not found on disk"):
            prod_splitter._load_dataset()

    def test_csv_file_load_valueerror(self, tmp_path, split_holdout_config, dummy_dataset):
        """
        Test that loading a non-CSV file raises a ValueError.
        """
        path = tmp_path / "raw_data.txt"
        dummy_dataset.to_string(path)
        data_path = DataPathConfig(raw_data_path=path)

        prod_splitter = SplitProductionSimulation(data_path, split_holdout_config)

        with pytest.raises(ValueError, match="must be in '.csv' format"):
            prod_splitter._load_dataset()

    def test_load_dataset_success(self, tmp_path, split_holdout_config, dummy_dataset):
        """
        Test that loading a valid CSV file works correctly.
        """
        path = tmp_path / "raw_data.csv"
        dummy_dataset.to_csv(path, index=False)

        data_path = DataPathConfig(raw_data_path=path)

        prod_splitter = SplitProductionSimulation(data_path, split_holdout_config)

        df = prod_splitter._load_dataset()

        pd.testing.assert_frame_equal(df, dummy_dataset)


class TestSplitProductionSimulationSave:
    @pytest.mark.parametrize(
        "param_name, bad_value",
        [
            ("df_train", 123),
            ("df_prod", pd.Series(1)),
            ("interim_metadata", [1, 2, 3]),
            ("holdout_metadata", "unknown"),
        ],
    )
    def test_split_prod_save_raises_typeerror(self, param_name, bad_value):
        """
        Test that the _save method raises TypeError when provided with incorrect types for its parameters.
        """
        kwargs = {
            "df_train": MagicMock(spec=pd.DataFrame),
            "df_prod": MagicMock(spec=pd.DataFrame),
            "interim_metadata": MagicMock(spec=dict),
            "holdout_metadata": MagicMock(spec=dict),
        }

        kwargs[param_name] = bad_value

        with pytest.raises(TypeError):
            SplitProductionSimulation(
                data_path_config=MagicMock(spec=DataPathConfig),
                split_config=MagicMock(spec=SplitHoldoutConfig),
            )._save(**kwargs)

    def test_save_success(self, tmp_path, split_holdout_config, dummy_dataset):
        """
        Test that the _save method correctly saves the training and production datasets along with their metadata.
        """
        data_path_config = MagicMock(spec=DataPathConfig)

        data_path_config.split_training_path = tmp_path / "interim" / "train.csv"
        data_path_config.split_interim_metadata_path = tmp_path / "interim" / "train_metadata.json"

        data_path_config.split_production_path = tmp_path / "production" / "production.csv"
        data_path_config.split_production_metadata_path = tmp_path / "production" / "production_metadata.json"

        df_train = dummy_dataset.iloc[:5]
        df_prod = dummy_dataset.iloc[5:]

        train_metadata: dict = {
            "num_records": len(df_train),
            "training_path": f"{data_path_config.split_training_path}",
        }

        production_metadata: dict = {
            "num_records": len(df_prod),
            "production_path": f"{data_path_config.split_production_path}",
        }

        split_prod = SplitProductionSimulation(
            data_path_config=data_path_config,
            split_config=split_holdout_config,
        )

        split_prod._save(df_train, df_prod, train_metadata, production_metadata)

        df_train_load = pd.read_csv(data_path_config.split_training_path)
        df_prod_load = pd.read_csv(data_path_config.split_production_path)

        with open(data_path_config.split_interim_metadata_path, mode="r", encoding="utf-8") as file:
            train_metadata_load = json.load(file)

        with open(data_path_config.split_production_metadata_path, mode="r", encoding="utf-8") as file:
            production_metadata_load = json.load(file)

        pd.testing.assert_frame_equal(df_train_load, df_train.reset_index(drop=True))
        pd.testing.assert_frame_equal(df_prod_load, df_prod.reset_index(drop=True))

        assert train_metadata_load == train_metadata
        assert production_metadata_load == production_metadata


class TestSplitProductionSimulationSaveDailyBatches:
    def test_split_prod_save_daily_batches_raises_typeerror(self):
        """
        Test that _save_daily_batches raises TypeError when df_prod is not a pandas DataFrame.
        """
        with pytest.raises(TypeError):
            SplitProductionSimulation(
                data_path_config=MagicMock(spec=DataPathConfig),
                split_config=MagicMock(spec=SplitHoldoutConfig),
            )._save_daily_batches(df_prod="string")

    def test_split_prod_save_daily_batches_success(self, tmp_path, dummy_dataset, split_holdout_config):
        """
        Test that _save_daily_batches splits the production dataset into daily CSV chunks and writes metadata.
        """
        data_path_config = MagicMock(spec=DataPathConfig)
        data_path_config.split_daily_batches_metadata_path = tmp_path / "production" / "metadata_production.json"
        data_path_config.split_daily_batches_path = tmp_path / "production"

        split_prod = SplitProductionSimulation(
            data_path_config=data_path_config,
            split_config=split_holdout_config,
        )
        split_prod._save_daily_batches(dummy_dataset)

        with open(data_path_config.split_daily_batches_metadata_path, mode="r", encoding="utf-8") as file:
            metadata_production_load = json.load(file)

        number_file = math.ceil(len(dummy_dataset) / split_holdout_config.daily_split_batch_size)
        dummy_dataset_concat = pd.concat(
            pd.read_csv(data_path_config.split_daily_batches_path / f"{batch_path}")
            for batch_path in metadata_production_load["path_batch_files"]
        )

        assert metadata_production_load["number_file"] == number_file
        assert metadata_production_load["number_datapoint_per_file"] == split_holdout_config.daily_split_batch_size
        pd.testing.assert_frame_equal(
            dummy_dataset,
            dummy_dataset_concat.reset_index(drop=True),
        )
        assert len(list(data_path_config.split_daily_batches_path.glob("day_*.csv"))) == number_file


class TestSplitProductionSimulationExecute:
    def test_execute_returns_training_dataframe(self, tmp_path, dummy_dataset, split_holdout_config):
        """
        Test that execute() orchestrates loading, splitting, saving datasets, metadata, and daily batches.
        """
        data_path_config = MagicMock(spec=DataPathConfig)

        data_path_config.raw_data_path = tmp_path / "raw_dataset" / "raw_dataset.csv"
        Path(data_path_config.raw_data_path).parent.mkdir(parents=True, exist_ok=True)

        data_path_config.split_training_path = tmp_path / "interim" / "training.csv"
        data_path_config.split_interim_metadata_path = tmp_path / "interim" / "training_metadata.json"

        data_path_config.split_production_path = tmp_path / "production" / "production_dataset.csv"
        data_path_config.split_production_metadata_path = tmp_path / "production" / "production_metadata.json"

        data_path_config.split_daily_batches_path = tmp_path / "production" / "daily_batches"
        data_path_config.split_daily_batches_metadata_path = (
            data_path_config.split_daily_batches_path / "metadata_batch_production.json"
        )

        dummy_dataset.to_csv(data_path_config.raw_data_path, index=False)

        split_prod = SplitProductionSimulation(
            data_path_config=data_path_config,
            split_config=split_holdout_config,
        )

        df_train_returned = split_prod.execute()

        train_record_number = int(len(dummy_dataset) * (1 - split_holdout_config.holdout_split))
        train_dataset_config = dummy_dataset.sort_values(by="MJD", ascending=True).iloc[:train_record_number]
        production_dataset_config = dummy_dataset.sort_values(by="MJD", ascending=True).iloc[train_record_number:]

        assert isinstance(df_train_returned, pd.DataFrame)
        pd.testing.assert_frame_equal(
            df_train_returned.reset_index(drop=True),
            train_dataset_config.reset_index(drop=True),
        )

        df_train_load = pd.read_csv(data_path_config.split_training_path)
        with open(data_path_config.split_interim_metadata_path, "r", encoding="utf-8") as file:
            interim_metadata_load = json.load(file)

        df_production_load = pd.read_csv(data_path_config.split_production_path)
        with open(data_path_config.split_production_metadata_path, "r", encoding="utf-8") as file:
            production_metadata_load = json.load(file)

        with open(data_path_config.split_daily_batches_metadata_path, "r", encoding="utf-8") as file:
            production_batch_metadata_load = json.load(file)

        pd.testing.assert_frame_equal(
            df_train_load.reset_index(drop=True),
            train_dataset_config.reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            df_production_load.reset_index(drop=True),
            production_dataset_config.reset_index(drop=True),
        )

        assert interim_metadata_load["num_records"] == len(train_dataset_config)
        assert interim_metadata_load["raw_path"] == str(data_path_config.raw_data_path)
        assert interim_metadata_load["training_path"] == str(data_path_config.split_training_path)
        assert interim_metadata_load["train_mjd_min"] == train_dataset_config["MJD"].iloc[0]
        assert interim_metadata_load["train_mjd_max"] == train_dataset_config["MJD"].iloc[-1]

        assert production_metadata_load["num_records"] == len(production_dataset_config)
        assert production_metadata_load["production_path"] == str(data_path_config.split_production_path)
        assert production_metadata_load["prod_mjd_min"] == production_dataset_config["MJD"].iloc[0]
        assert production_metadata_load["prod_mjd_max"] == production_dataset_config["MJD"].iloc[-1]

        assert production_batch_metadata_load["number_file"] == len(
            list(data_path_config.split_daily_batches_path.glob("day_*.csv"))
        )
        assert (
            production_batch_metadata_load["number_datapoint_per_file"] == split_holdout_config.daily_split_batch_size
        )

    def test_execute_propagates_load_error_and_does_not_save(self, tmp_path, split_holdout_config):
        """
        Test that execute() fails fast on missing raw data without writing partial output files.
        """
        data_path_config = MagicMock(spec=DataPathConfig)
        data_path_config.raw_data_path = tmp_path / "missing_raw.csv"
        data_path_config.split_training_path = tmp_path / "interim" / "training.csv"
        data_path_config.split_production_path = tmp_path / "production" / "production_dataset.csv"

        split_prod = SplitProductionSimulation(
            data_path_config=data_path_config,
            split_config=split_holdout_config,
        )

        with pytest.raises(FileNotFoundError, match="Raw dataset file not found on disk"):
            split_prod.execute()

        assert not data_path_config.split_training_path.exists()
        assert not data_path_config.split_production_path.exists()

    def test_execute_relative_to_project_root(self, tmp_path, monkeypatch, dummy_dataset, split_holdout_config):
        """
        Test that execute() stores project-relative paths when files are located inside PROJECT_ROOT.
        """
        monkeypatch.setattr("src.data.holdout_split_data.PROJECT_ROOT", tmp_path)

        data_path_config = MagicMock(spec=DataPathConfig)
        data_path_config.raw_data_path = tmp_path / "data" / "raw" / "raw_dataset.csv"
        data_path_config.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
        dummy_dataset.to_csv(data_path_config.raw_data_path, index=False)

        data_path_config.split_training_path = tmp_path / "data" / "interim" / "training.csv"
        data_path_config.split_interim_metadata_path = tmp_path / "data" / "interim" / "training_metadata.json"
        data_path_config.split_production_path = tmp_path / "data" / "production" / "production.csv"
        data_path_config.split_production_metadata_path = tmp_path / "data" / "production" / "production_metadata.json"
        data_path_config.split_daily_batches_path = tmp_path / "data" / "production" / "daily_batches"
        data_path_config.split_daily_batches_metadata_path = (
            data_path_config.split_daily_batches_path / "metadata_batch.json"
        )

        split_prod = SplitProductionSimulation(
            data_path_config=data_path_config,
            split_config=split_holdout_config,
        )
        split_prod.execute()

        with open(data_path_config.split_interim_metadata_path, "r", encoding="utf-8") as file:
            interim_metadata = json.load(file)
        with open(data_path_config.split_production_metadata_path, "r", encoding="utf-8") as file:
            production_metadata = json.load(file)

        assert interim_metadata["raw_path"] == "/data/raw/raw_dataset.csv"
        assert interim_metadata["training_path"] == "/data/interim/training.csv"
        assert production_metadata["production_path"] == "/data/production/production.csv"
