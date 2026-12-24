#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

OUTPUT_FILE = "clean_sample.csv"


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact.
    logger.info("Loading input artifact %s", args.input_artifact)
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)
    logger.info("Loaded %d rows", len(df))

    logger.info("Keeping prices from $%.2f to $%.2f", args.min_price, args.max_price)
    rows_before = len(df)
    idx = df["price"].between(args.min_price, args.max_price)
    df = df[idx].copy()
    logger.info("Dropped %d price outliers, %d rows left", rows_before - len(df), len(df))

    # Missing values are kept on purpose: the inference pipeline imputes them, so
    # they are treated the same way in training and in production.
    logger.info("Converting last_review to datetime")
    df["last_review"] = pd.to_datetime(df["last_review"])

    # Drop listings located outside of the NYC area
    logger.info("Keeping listings inside the NYC boundaries")
    rows_before = len(df)
    idx = df["longitude"].between(-74.25, -73.50) & df["latitude"].between(40.5, 41.2)
    df = df[idx].copy()
    logger.info("Dropped %d listings outside NYC, %d rows left", rows_before - len(df), len(df))

    logger.info("Saving cleaned data to %s", OUTPUT_FILE)
    df.to_csv(OUTPUT_FILE, index=False)

    logger.info("Uploading %s to Weights & Biases", args.output_artifact)
    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file(OUTPUT_FILE)
    run.log_artifact(artifact)

    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name and version of the W&B artifact to clean, for example sample.csv:latest",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the W&B artifact to create with the cleaned data",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output artifact, used to group artifacts in W&B",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Short description of the output artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum nightly price in dollars to keep (inclusive)",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum nightly price in dollars to keep (inclusive)",
        required=True,
    )

    args = parser.parse_args()
    go(args)
