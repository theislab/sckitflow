# Disk layout and partitions

**If the data fits in memory, keep the existing row order and use `chunk_size=1`.**
If only one side fits, optimize the layout of the side you stream from disk.

## Grouping rows for chunked reads

Store rows from the same population together. Each read needs `chunk_size` consecutive
eligible rows from one group. Even the shortest eligible run must fit a full chunk.

Group columns define populations. Partition columns also include the fields that
select rows, such as role and split. Adding `split_by=A.obs["split"]` to the
[dose-response example](example_experiments.md#dose-response-by-cell-line) and building it
with `dm = config.build()` gives these columns.

```python
dm.source_group_cols      # ("cell_line",)
dm.target_group_cols      # ("cell_line", "drug", "dose")
dm.source_partition_cols  # ("is_control", "split", "cell_line")
dm.target_partition_cols  # ("is_control", "split", "cell_line", "drug", "dose")
```

If both sides share a file, separate them by role first. Sort each side independently,
keeping all matrices aligned with observation IDs.

Sources are held in memory by default. To stream both sides with different read sizes,
choose a chunk size for each side that divides the batch size and fits its shortest run.

```python
loaders = dm.get_dataloaders(
    adata, batch_size=256, chunk_size=16, source_in_memory=False, source_chunk_size=64
)
```

## Reusing a layout across runs

| What changes? | Recommended layout |
| --- | --- |
| Only the training seed | Sort once by partition columns. |
| Whole groups change splits | Sort by stable group columns. Update only the split labels. |
| Individual cells change splits | Random labels can break up runs. Use single-row reads if cells must be drawn independently. |

**TODO** Explore assigning contiguous blocks within each group to splits. Changing the
split seed would then leave the matrices in place, but cells in a block would always
move together.
