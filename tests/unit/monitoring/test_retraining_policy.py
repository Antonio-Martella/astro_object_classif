from dataclasses import replace

import pytest

from configs.pipeline_config import RetrainingPolicyConfig
from src.monitoring.retraining_policy import AstroRetrainingPolicy


@pytest.fixture
def policy_config():
    return RetrainingPolicyConfig(
        metric_to_monitor="f1_macro",
        consecutive_critical_threshold=2,
        catastrophic_drop_threshold=0.15,
        max_drift_ratio=0.5,
        cooldown_batches=2,
    )


class TestAstroRetrainingPolicyInit:
    def test_init_invalid_types_raises_typeerror(self):
        """
        Test that AstroRetrainingPolicy raises TypeError on invalid argument types.
        """
        with pytest.raises(TypeError):
            AstroRetrainingPolicy(retraining_policy_config="invalid")

    @pytest.mark.parametrize(
        "field, bad_value",
        [
            ("consecutive_critical_threshold", 0),
            ("catastrophic_drop_threshold", 0.0),
            ("catastrophic_drop_threshold", 1.5),
            ("max_drift_ratio", 0.0),
            ("max_drift_ratio", 1.2),
            ("cooldown_batches", -1),
        ],
    )
    def test_init_invalid_config_values_raises_valueerror(self, field, bad_value, policy_config):
        """
        Test that AstroRetrainingPolicy raises ValueError when threshold parameters are out of valid bounds.
        """
        bad_cfg = replace(policy_config, **{field: bad_value})
        with pytest.raises(ValueError):
            AstroRetrainingPolicy(retraining_policy_config=bad_cfg)


class TestAstroRetrainingPolicyEvaluate:
    def test_evaluate_invalid_types_raises_typeerror(self, policy_config):
        """
        Test that evaluate() raises TypeError when inputs have invalid types.
        """
        policy = AstroRetrainingPolicy(retraining_policy_config=policy_config)

        with pytest.raises(TypeError):
            policy.evaluate(name_file=123, daily_drift={}, daily_performance={}, past_report={})

    def test_evaluate_ok_status_does_not_trigger_retraining(self, policy_config):
        """
        Test that evaluate() does not trigger retraining when both drift and performance are healthy.
        """
        policy = AstroRetrainingPolicy(retraining_policy_config=policy_config)

        daily_drift = {
            "day_1.csv": {
                "features_drift": {
                    "drift_ratio": 0.0,
                    "drifted_features_count": 0,
                    "total_features_count": 4,
                    "drifted_features": [],
                },
                "prediction_drift": {"prediction_drift_detected": False},
                "true_target_drift": {"target_drift_detected": False},
            }
        }
        daily_performance = {
            "day_1.csv": {
                "alarm": {"severity": "OK"},
                "delta": {"f1_macro": 0.01},
            }
        }
        past_report = {}

        result = policy.evaluate(
            name_file="day_1.csv",
            daily_drift=daily_drift,
            daily_performance=daily_performance,
            past_report=past_report,
        )

        assert "day_1.csv" in result
        assert result["day_1.csv"]["drift"]["triggered"] is False
        assert result["day_1.csv"]["performance"]["triggered"] is False
        assert result["day_1.csv"]["decision"]["retraining"] is False

    def test_evaluate_high_drift_with_healthy_performance_monitors_only(self, policy_config):
        """
        Test that evaluate() does not trigger retraining when drift is high but performance is healthy.
        """
        policy = AstroRetrainingPolicy(retraining_policy_config=policy_config)

        daily_drift = {
            "day_2.csv": {
                "features_drift": {
                    "drift_ratio": 0.75,
                    "drifted_features_count": 3,
                    "total_features_count": 4,
                    "drifted_features": ["u", "g", "r"],
                },
                "prediction_drift": {"prediction_drift_detected": True},
                "true_target_drift": {"target_drift_detected": False},
            }
        }
        daily_performance = {
            "day_2.csv": {
                "alarm": {"severity": "OK"},
                "delta": {"f1_macro": 0.0},
            }
        }
        past_report = {}

        result = policy.evaluate(
            name_file="day_2.csv",
            daily_drift=daily_drift,
            daily_performance=daily_performance,
            past_report=past_report,
        )

        assert result["day_2.csv"]["drift"]["triggered"] is True
        assert result["day_2.csv"]["decision"]["retraining"] is False
        assert "monitoring" in result["day_2.csv"]["decision"]["reason"]

    def test_evaluate_high_drift_on_unlabeled_batch_triggers_retraining(self, policy_config):
        """
        Test that evaluate() triggers retraining when drift exceeds threshold on an unlabeled batch.
        """
        policy = AstroRetrainingPolicy(retraining_policy_config=policy_config)

        daily_drift = {
            "day_3.csv": {
                "features_drift": {
                    "drift_ratio": 0.75,
                    "drifted_features_count": 3,
                    "total_features_count": 4,
                    "drifted_features": ["u", "g", "r"],
                },
                "prediction_drift": {"prediction_drift_detected": True},
                "true_target_drift": {},
            }
        }
        past_report = {}

        result = policy.evaluate(
            name_file="day_3.csv",
            daily_drift=daily_drift,
            daily_performance={},
            past_report=past_report,
        )

        assert result["day_3.csv"]["drift"]["triggered"] is True
        assert result["day_3.csv"]["decision"]["retraining"] is True
        assert result["day_3.csv"]["decision"]["primary_trigger"] == "DRIFT_DETECTED"
