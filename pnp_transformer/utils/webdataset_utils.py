"""
WebDataset utilities for streaming tar shard iteration.

Provides ``tarfile_to_samples``, a pipeline filter that streams tar entries
and groups them by sample key (common filename prefix).  Handles duplicate
filenames across shards gracefully.

Adapted from MegaPose (https://github.com/megapose6d/megapose6d/blob/master/src/megapose/utils/webdataset.py)
"""

from webdataset import filters
from webdataset.handlers import reraise_exception
from webdataset.tariterators import (
    base_plus_ext,
    tar_file_expander,
    url_opener,
    valid_sample,
)


def group_by_keys(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    Iterates over individual tar entries (each a dict with ``fname`` and
    ``data`` keys) and groups entries sharing the same filename prefix
    into a single sample dict.

    Yields dicts of the form::

        {"__key__": "000001_000042", "rgb.jpg": <bytes>, "camera.json": <bytes>, ...}

    Duplicate suffixes within the same sample are flagged via a
    ``__bad__`` key so downstream consumers can filter them.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    :param suffixes: optional allow-list of suffixes to keep
    :param handler: error handler
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)

        if not filesample or "fname" not in filesample:
            continue

        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        if current_sample is None or prefix != current_sample["__key__"]:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffix in current_sample:
            print(
                f"{fname}: duplicate file name in tar file {suffix} "
                f"{current_sample.keys()}"
            )
            current_sample["__bad__"] = True
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_samples(src, handler=reraise_exception):
    """Compose URL opener → tar expander → group-by-keys into a sample stream."""
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys(files, handler=handler)
    return samples


tarfile_to_samples = filters.pipelinefilter(tarfile_samples)
"""Pipeline-filter version of :func:`tarfile_samples`.

Usage inside a ``wds.DataPipeline``::

    pipeline = wds.DataPipeline(
        wds.ResampledShards(tar_files),
        tarfile_to_samples(),
        ...
    )
"""
