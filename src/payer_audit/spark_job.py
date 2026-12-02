"""Local PySpark peer benchmarking for source-local synthetic claim lines.

The Spark input is the existing chronological synthetic claim table.  Only the
chronological ``train`` partition contributes to provider amounts and peer
references; validation and test lines are never used to fit those references.
All money stays in integer cents until a charge-per-service rate is required.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ["specialty", "cpt_code", "service_year", "setting"]
CELL_KEYS = ["provider_id", *KEYS]
MIN_PEERS = 5
EPSILON = 1e-9


def _spark_schema():
    from pyspark.sql.types import (
        IntegerType, LongType, ShortType, StringType, StructField,
        StructType, TimestampType,
    )

    claim_schema = StructType([
        StructField("source", StringType(), True),
        StructField("claim_id", StringType(), False),
        StructField("line_id", StringType(), False),
        StructField("provider_id", StringType(), False),
        StructField("patient_id", StringType(), True),
        # Existing Arrow files store local timestamps as INT64 nanoseconds.
        # Read the physical value explicitly, then convert in Spark below.
        StructField("service_date", LongType(), True),
        StructField("specialty", StringType(), True),
        StructField("code_system", StringType(), True),
        StructField("cpt_code", StringType(), True),
        StructField("units", ShortType(), True),
        StructField("billed_cents", LongType(), True),
        StructField("currency", StringType(), True),
        StructField("setting", StringType(), True),
    ])
    split_schema = StructType([
        StructField("claim_id", StringType(), False),
        StructField("line_id", StringType(), False),
        StructField("dataset_id", StringType(), True),
        StructField("partition", StringType(), False),
    ])
    return claim_schema, split_schema


def create_spark_session(app_name: str = "payer-audit-unit5"):
    """Start a bounded local Spark session and pin workers to this interpreter."""
    from pyspark.sql import SparkSession

    package_root = str(Path(__file__).resolve().parents[1])
    worker_paths = [path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]
    if package_root not in worker_paths:
        worker_paths.insert(0, package_root)
    os.environ["PYTHONPATH"] = os.pathsep.join(worker_paths)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
    )
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    return session


def _build_cell_aggregates(train_df):
    """Build one provider/cell observation and its leave-one-provider-out peers."""
    from pyspark.sql import functions as F

    cells = (
        train_df.groupBy(*CELL_KEYS)
        .agg(
            F.count(F.lit(1)).cast("long").alias("line_count"),
            F.countDistinct("claim_id").cast("long").alias("claim_count"),
            F.sum("billed_cents").cast("long").alias("total_billed_cents"),
            F.sum("units").cast("long").alias("service_units"),
        )
        .withColumn(
            "charge_per_service",
            F.col("total_billed_cents") / (F.lit(100.0) * F.col("service_units")),
        )
    )
    reference_base = cells.groupBy(*KEYS).agg(
        F.count("provider_id").cast("long").alias("all_peer_count"),
        F.avg("charge_per_service").alias("all_peer_mean"),
    )
    centered = cells.alias("cell").join(
        reference_base.select(*KEYS, "all_peer_mean").alias("mean"), on=KEYS, how="inner"
    ).withColumn(
        "squared_deviation",
        F.pow(F.col("charge_per_service") - F.col("all_peer_mean"), 2),
    )
    reference = reference_base.join(
        centered.groupBy(*KEYS).agg(F.sum("squared_deviation").alias("peer_ss")),
        on=KEYS,
        how="inner",
    ).withColumn(
        "all_peer_variance", F.try_divide(F.col("peer_ss"), F.col("all_peer_count"))
    )
    c = cells.alias("c")
    r = reference.alias("r")
    joined = c.join(r, on=KEYS, how="left")
    other_count = F.col("all_peer_count") - F.lit(1)
    delta = F.col("charge_per_service") - F.col("all_peer_mean")
    peer_mean = F.col("all_peer_mean") - F.try_divide(delta, other_count)
    peer_variance = F.when(
        other_count > 0,
        F.greatest(
            F.lit(0.0),
            F.try_divide(
                F.col("peer_ss") - F.try_divide(F.col("all_peer_count") * F.pow(delta, 2), other_count),
                other_count,
            ),
        ),
    )
    peer_std = F.sqrt(peer_variance)
    return (
        joined
        .withColumn("peer_count", other_count.cast("long"))
        .withColumn("peer_mean", peer_mean)
        .withColumn("peer_variance", peer_variance)
        .withColumn("peer_std", peer_std)
        .withColumn(
            "peer_z_score",
            F.when(
                (F.col("peer_count") >= MIN_PEERS) & (F.col("peer_std") > EPSILON),
                (F.col("charge_per_service") - F.col("peer_mean")) / F.col("peer_std"),
            ),
        )
        .withColumn(
            "peer_status",
            F.when(F.col("peer_count") < MIN_PEERS, F.lit("INSUFFICIENT_PEERS"))
            .when(F.col("peer_std") <= EPSILON, F.lit("ZERO_VARIANCE"))
            .otherwise(F.lit("SUPPORTED_REFERENCE")),
        )
        .drop("peer_ss")
    )


def _provider_features(cells, train_lines):
    from pyspark.sql import functions as F

    return (
        cells.groupBy("provider_id")
        .agg(
            F.sum("line_count").cast("long").alias("claim_line_count"),
            F.sum("total_billed_cents").cast("long").alias("total_billed_cents"),
            F.sum("service_units").cast("long").alias("service_unit_count"),
            F.count(F.lit(1)).cast("long").alias("provider_procedure_cell_count"),
            F.count("peer_z_score").cast("long").alias("supported_peer_cell_count"),
            F.avg("charge_per_service").alias("mean_cell_charge_per_service_usd"),
            F.max("charge_per_service").alias("max_cell_charge_per_service_usd"),
            F.avg("peer_z_score").alias("mean_peer_z_score"),
            F.avg(F.abs("peer_z_score")).alias("mean_absolute_peer_z_score"),
            F.avg("peer_count").alias("mean_peer_support_count"),
        )
        .join(
            train_lines.groupBy("provider_id")
            .agg(F.countDistinct("claim_id").cast("long").alias("claim_count")),
            on="provider_id",
            how="left",
        )
        .withColumn("total_billed_usd", F.col("total_billed_cents") / F.lit(100.0))
        .withColumn(
            "charge_per_service_usd",
            F.col("total_billed_cents") / (F.lit(100.0) * F.col("service_unit_count")),
        )
        .withColumn(
            "lines_per_claim",
            F.col("claim_line_count") / F.when(F.col("claim_count") > 0, F.col("claim_count")),
        )
        .withColumn(
            "peer_supported_fraction",
            F.col("supported_peer_cell_count") / F.col("provider_procedure_cell_count"),
        )
    )


def _capture_explain(df, mode: str) -> str:
    from io import StringIO

    target = StringIO()
    with contextlib.redirect_stdout(target):
        df.explain(mode)
    return target.getvalue()


def _pandas_expected_cells(root: Path, profile: str) -> pd.DataFrame:
    lines = pd.read_parquet(root / "data" / "synthetic" / profile / "claim_lines.parquet")
    split = pd.read_csv(root / "data" / "splits" / f"{profile}_chronological_lines.csv", dtype={"line_id": str})
    lines["line_id"] = lines["line_id"].astype(str)
    joined = lines.merge(split[["claim_id", "line_id", "partition"]], on=["claim_id", "line_id"], how="inner", validate="one_to_one")
    train = joined.loc[
        joined["partition"].eq("train")
        & joined["source"].eq("SYNTH")
        & joined["currency"].eq("USD")
        & joined["code_system"].eq("DEMO")
        & joined["billed_cents"].notna()
        & joined["units"].gt(0)
        & joined["service_date"].notna()
        & joined["provider_id"].notna()
        & joined["specialty"].notna()
        & joined["cpt_code"].notna()
        & joined["setting"].notna()
    ].copy()
    train["service_year"] = pd.to_datetime(train["service_date"]).dt.year.astype("int32")
    expected = (
        train.groupby(CELL_KEYS, observed=True, dropna=False)
        .agg(
            line_count=("claim_id", "size"),
            claim_count=("claim_id", "nunique"),
            total_billed_cents=("billed_cents", "sum"),
            service_units=("units", "sum"),
        )
        .reset_index()
    )
    expected["charge_per_service"] = expected.total_billed_cents / (100.0 * expected.service_units)
    stats = expected.groupby(KEYS, observed=True).charge_per_service.agg(
        all_peer_count="count", all_peer_mean="mean"
    ).reset_index()
    expected = expected.merge(stats, on=KEYS, validate="many_to_one")
    expected["squared_deviation"] = np.square(expected.charge_per_service - expected.all_peer_mean)
    centered = expected.groupby(KEYS, observed=True).squared_deviation.sum().rename("peer_ss").reset_index()
    stats = stats.merge(centered, on=KEYS, validate="one_to_one")
    stats["all_peer_variance"] = stats.peer_ss / stats.all_peer_count
    expected = expected.drop(columns=["all_peer_count", "all_peer_mean", "squared_deviation"]).merge(
        stats, on=KEYS, validate="many_to_one"
    )
    expected["peer_count"] = expected.all_peer_count - 1
    denominator = expected.peer_count.where(expected.peer_count > 0)
    delta = expected.charge_per_service - expected.all_peer_mean
    expected["peer_mean"] = expected.all_peer_mean - delta / denominator
    expected["peer_variance"] = (
        expected.peer_ss - expected.all_peer_count * np.square(delta) / denominator
    ) / denominator
    expected.loc[expected.peer_count <= 0, "peer_variance"] = np.nan
    expected["peer_variance"] = expected.peer_variance.clip(lower=0)
    expected["peer_std"] = np.sqrt(expected.peer_variance)
    evaluable = expected.peer_count.ge(MIN_PEERS) & expected.peer_std.gt(EPSILON)
    expected["peer_z_score"] = np.nan
    expected.loc[evaluable, "peer_z_score"] = (
        expected.loc[evaluable, "charge_per_service"] - expected.loc[evaluable, "peer_mean"]
    ) / expected.loc[evaluable, "peer_std"]
    return expected


def _parity_report(expected: pd.DataFrame, actual: pd.DataFrame, source_rows: int) -> dict[str, Any]:
    expected = expected.sort_values(CELL_KEYS).reset_index(drop=True)
    actual = actual.sort_values(CELL_KEYS).reset_index(drop=True)
    key_match = True
    for column in CELL_KEYS:
        left, right = expected[column], actual[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            key_match &= bool(np.array_equal(left.to_numpy(), right.to_numpy()))
        else:
            key_match &= bool(left.astype("string").fillna("<NA>").equals(right.astype("string").fillna("<NA>")))
    metrics: dict[str, Any] = {
        "source_training_line_count": int(source_rows),
        "provider_procedure_group_count_pandas": int(len(expected)),
        "provider_procedure_group_count_spark": int(len(actual)),
        "group_keys_exact": bool(key_match),
        "integer_fields_exact": {},
        "floating_fields_max_abs_diff": {},
        "floating_tolerance": {"rtol": 1e-10, "atol": 1e-10},
    }
    for name in ("line_count", "claim_count", "total_billed_cents", "service_units", "peer_count", "all_peer_count"):
        left = expected[name].to_numpy(dtype=np.int64)
        right = actual[name].to_numpy(dtype=np.int64)
        metrics["integer_fields_exact"][name] = bool(np.array_equal(left, right))
    for name in ("charge_per_service", "peer_mean", "peer_variance", "peer_std", "peer_z_score"):
        left = expected[name].to_numpy(dtype=np.float64)
        right = actual[name].to_numpy(dtype=np.float64)
        same_nan = np.array_equal(np.isnan(left), np.isnan(right))
        finite = np.isfinite(left) & np.isfinite(right)
        difference = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
        metrics["floating_fields_max_abs_diff"][name] = difference
        metrics.setdefault("floating_fields_close", {})[name] = bool(
            same_nan and np.allclose(left[finite], right[finite], rtol=1e-10, atol=1e-10)
        )
    metrics["passed"] = bool(
        key_match
        and all(metrics["integer_fields_exact"].values())
        and all(metrics["floating_fields_close"].values())
    )
    return metrics


def run_spark_profile(profile: str, root: str | Path, *, sample_only: bool = False) -> dict[str, Any]:
    """Execute RDD, DataFrame, SQL, partitioned Parquet and parity workflows."""
    if profile not in {"pilot", "main", "external_validation"}:
        raise ValueError(f"Unsupported profile: {profile}")
    from pyspark.sql import functions as F

    root = Path(root).resolve()
    output = root / "data" / "processed" / "unit5" / "spark_features" / profile
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    spark = create_spark_session(f"payer-audit-unit5-{profile}")
    try:
        claim_schema, split_schema = _spark_schema()
        lines_path = root / "data" / "synthetic" / profile / "claim_lines.parquet"
        split_path = root / "data" / "splits" / f"{profile}_chronological_lines.csv"
        raw = spark.read.schema(claim_schema).parquet(str(lines_path))
        split = (
            spark.read.option("header", True).schema(split_schema).csv(str(split_path))
            .select("claim_id", "line_id", "partition")
        )
        raw = raw.withColumn("line_id", F.col("line_id").cast("string"))
        joined = raw.join(split, on=["claim_id", "line_id"], how="inner")
        joined = joined.withColumn(
            "service_date",
            F.expr("timestamp_micros(CAST(service_date / 1000 AS BIGINT))"),
        )
        valid = joined.filter(
            (F.col("source") == "SYNTH")
            & (F.col("currency") == "USD")
            & (F.col("code_system") == "DEMO")
            & F.col("billed_cents").isNotNull()
            & (F.col("billed_cents") >= 0)
            & F.col("units").isNotNull()
            & (F.col("units") > 0)
            & F.col("service_date").isNotNull()
            & F.col("provider_id").isNotNull()
            & F.col("specialty").isNotNull()
            & F.col("cpt_code").isNotNull()
            & F.col("setting").isNotNull()
        ).withColumn("service_year", F.year("service_date").cast("int"))
        train = valid.filter(F.col("partition") == "train").cache()
        source_row_count = int(valid.count())
        train_row_count = int(train.count())
        cells = _build_cell_aggregates(train).cache()
        cell_count = int(cells.count())

        # RDD use case: per-provider integer-cent totals. Only 500 aggregate rows
        # are collected, never the source claim-line RDD.
        rdd_totals = (
            train.rdd
            .filter(lambda row: row.provider_id is not None and row.billed_cents is not None and row.billed_cents >= 0)
            .map(lambda row: (row.provider_id, int(row.billed_cents)))
            .reduceByKey(lambda left, right: left + right)
        )
        rdd_provider_count = int(rdd_totals.count())
        rdd_small = dict(rdd_totals.collect())
        dataframe_small = {
            row["provider_id"]: int(row["total_billed_cents"])
            for row in train.groupBy("provider_id").agg(F.sum("billed_cents").alias("total_billed_cents")).collect()
        }
        rdd_dataframe_parity = rdd_small == dataframe_small

        # Spark SQL is an equivalent aggregate over the same filtered training rows.
        train.createOrReplaceTempView("unit5_train_claim_lines")
        sql_summary = spark.sql("""
            SELECT specialty, COUNT(*) AS claim_line_count,
                   COUNT(DISTINCT provider_id) AS provider_count,
                   SUM(billed_cents) AS total_billed_cents,
                   SUM(units) AS total_service_units
            FROM unit5_train_claim_lines
            GROUP BY specialty
            ORDER BY specialty
        """)
        sql_rows = [row.asDict(recursive=True) for row in sql_summary.collect()]

        cells_path = output / "provider_procedure_cells_partitioned"
        cells.write.mode("overwrite").partitionBy("service_year", "setting").parquet(str(cells_path))
        features = _provider_features(cells, train)
        feature_path = output / "provider_amount_utilization_features.parquet"
        features.write.mode("overwrite").parquet(str(feature_path))

        filtered_read = (
            spark.read.parquet(str(cells_path))
            .filter((F.col("service_year") == 2025) & (F.col("setting") == "office"))
            .select("provider_id", "specialty", "cpt_code", "service_year", "setting", "charge_per_service", "peer_count", "peer_mean", "peer_std")
        )
        formatted_plan = _capture_explain(filtered_read, "formatted")
        extended_plan = _capture_explain(filtered_read, "extended")
        plan_path = root / "reports" / "phase7" / "spark_execution_plan.txt"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(
            "=== DataFrame.explain('formatted') ===\n" + formatted_plan
            + "\n=== DataFrame.explain('extended') ===\n" + extended_plan,
            encoding="utf-8",
        )

        pandas_expected = _pandas_expected_cells(root, profile)
        spark_actual = pd.read_parquet(cells_path).sort_values(CELL_KEYS).reset_index(drop=True)
        # Align the Pandas cell field names with the Spark persisted schema.
        parity = _parity_report(pandas_expected, spark_actual, train_row_count)
        if not rdd_dataframe_parity:
            raise AssertionError("RDD and DataFrame provider billed-cent totals differ.")
        if not parity["passed"]:
            raise AssertionError(f"Spark/Pandas parity failed: {parity}")

        # Counts from the just-written partitioned table are also evidence that
        # partition columns can be read back from Parquet's directory layout.
        partitioned_count = int(spark.read.parquet(str(cells_path)).count())
        filtered_count = int(filtered_read.count())
        provider_count = int(features.count())
        result = {
            "profile": profile,
            "spark_version": spark.version,
            "master": spark.sparkContext.master,
            "python_executable": sys.executable,
            "default_parallelism": spark.sparkContext.defaultParallelism,
            "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
            "input_path": str(lines_path),
            "input_is_physically_partitioned": False,
            "input_row_count_after_validated_split_join": source_row_count,
            "training_line_count": train_row_count,
            "provider_procedure_cell_count": cell_count,
            "partitioned_parquet_cell_count": partitioned_count,
            "partition_filtered_2025_office_cell_count": filtered_count,
            "provider_feature_count": provider_count,
            "rdd": {
                "transformations": ["filter", "map", "reduceByKey"],
                "actions": ["count", "collect on 500 provider aggregates"],
                "provider_aggregate_count": rdd_provider_count,
                "dataframe_integer_cent_parity": bool(rdd_dataframe_parity),
            },
            "dataframe": {"join": "claim lines to chronological split by claim_id and line_id", "aggregations": ["count", "countDistinct", "sum", "mean", "population variance", "population standard deviation"]},
            "spark_sql": {"query": "provider and charge totals by specialty on chronological training lines", "specialty_group_count": len(sql_rows), "rows": sql_rows},
            "parquet": {
                "provider_cells_path": str(cells_path),
                "partition_columns": ["service_year", "setting"],
                "provider_features_path": str(feature_path),
            },
            "peer_definition": {
                "observation": "provider charge per service within specialty, code, service year and setting",
                "weighting": "equal provider weight",
                "variance": "population variance over other providers",
                "leave_one_provider_out": True,
                "minimum_other_providers": MIN_PEERS,
                "unsupported": "peer_z_score is null when peer support is below five or population standard deviation is zero",
                "source_partition": "chronological train only",
            },
            "spark_pandas_parity": parity,
            "catalyst_plan_path": str(plan_path),
            "catalyst_plan_evidence": {
                "formatted_plan_captured": bool(formatted_plan.strip()),
                "extended_plan_captured": bool(extended_plan.strip()),
                "partition_pruning_visible": "PartitionFilters" in formatted_plan,
                "parquet_scan_visible": "FileScan parquet" in formatted_plan or "Scan parquet" in formatted_plan,
                "filter_visible": "Filter" in formatted_plan or "Filter" in extended_plan,
                "projection_visible": "ReadSchema" in formatted_plan or "Project" in extended_plan,
                "exchange_visible": "Exchange" in formatted_plan or "Exchange" in extended_plan,
            },
            "elapsed_seconds": time.perf_counter() - started,
            "sample_only": bool(sample_only),
        }
        summary_path = root / "reports" / "phase7" / f"spark_summary_{profile}.json"
        summary_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        parity_path = root / "reports" / "phase7" / f"spark_parity_{profile}.json"
        parity_path.write_text(json.dumps(parity, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return result
    finally:
        spark.stop()


def worker_package_version(value: str = "probe") -> str:
    """Tiny serializable function used to verify installed wheel visibility on workers."""
    import payer_audit

    return f"{value}:{payer_audit.__version__}"
