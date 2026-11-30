# Apache Iceberg: study notes

These short notes were written for the upload tests of the Data Engineering Course Assistant and are released into the public
domain under CC0 1.0. They are a student's own summary of a topic that the course knowledge base does not cover.

## What Apache Iceberg is

Apache Iceberg is an open table format for very large analytic datasets. It was first built at Netflix and later donated to the
Apache Software Foundation. Iceberg does not store data itself: the data stays in ordinary files such as Parquet, ORC or Avro in
object storage, and Iceberg adds a layer of metadata on top that turns those files into a table. That layer gives the files
database-like behaviour: ACID transactions, schema evolution, hidden partitioning and time travel. Several engines can read and
write the same Iceberg table, for example Spark, Trino and Flink.

## Snapshots and time travel

Every successful write to an Iceberg table creates a new snapshot. A snapshot is the complete list of data files that make up the
table at that moment. Readers always see one consistent snapshot, so a query never mixes files from a write that is still running.
Because old snapshots are kept, you can query the table as it was in the past. This is called time travel. In Spark SQL you can
read an older version with TIMESTAMP AS OF followed by a point in time, or with VERSION AS OF followed by a snapshot ID. A table can
also be rolled back to an earlier snapshot. Old snapshots are removed with the expire_snapshots maintenance procedure, and after
that they can no longer be used for time travel.

## Schema evolution

Iceberg lets you add, drop, rename and reorder columns, and widen a column type (for example int to long), without rewriting the
data files. This works because Iceberg tracks every column by a unique field ID, not by its name. When a column is renamed, only the
name in the metadata changes; the field ID stays the same, so data files written before the rename are still read correctly. A
dropped column's ID is never reused, so an old file cannot accidentally fill a new column with old values.

## Hidden partitioning

In a classic Hive-style table, users must know how the table is partitioned and filter on the partition column themselves. Iceberg
uses hidden partitioning instead: the table is partitioned by a transform of a normal column, such as days(event_ts),
months(event_ts) or bucket(16, customer_id). Queries simply filter on event_ts, and Iceberg works out which partitions it can skip.
The partition scheme can also change over time (partition evolution) without rewriting the old data: old files keep the old
layout and new files use the new one.

## How the metadata is organised

An Iceberg table has three layers of metadata above the data files. The table metadata file (a JSON file) holds the schema, the
partition spec and the list of snapshots. Each snapshot points to a manifest list. A manifest list points to manifest files, and
each manifest file lists a group of data files together with column statistics such as minimum and maximum values and null counts.
Query engines use these statistics to skip data files that cannot match a filter.

## How a commit stays atomic

A catalog keeps a pointer to the current table metadata file. A writer prepares new data files and new metadata, then asks the
catalog to swap the pointer from the old metadata file to the new one in a single atomic operation. If another writer changed the
table first, the swap fails and the writer retries on top of the newer version. This is optimistic concurrency: no locks are held
while the data is written, and readers are never blocked.

## Practice exercises

Exercise 1: Explain in your own words why renaming a column in an Iceberg table does not break queries on older data files.

Exercise 2: Write a Spark SQL query that reads the events table as it was at midnight on 1 January 2026.
