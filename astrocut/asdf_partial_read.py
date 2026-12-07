"""
Partial reads of lz4-compressed ASDF binary blocks.

ASDF stores an lz4-compressed block as a sequence of independently compressed
chunks, each prefixed by a 4-byte big-endian compressed length (see
``asdf._compression.Lz4Compressor``).  Each compressed chunk in turn carries its
own uncompressed length, because asdf compresses with ``lz4.block``'s default
``store_size=True``.  The chunks are therefore independently addressable, and
only the chunks overlapping a requested range of rows need to be decompressed.
For a small cutout out of a full Roman WFI detector this replaces a ~67 MB
decompression with a few MB.

The walk over the chunk headers stops as soon as the chunks cover the last row
the caller asked for, and, where the underlying filesystem can serve a ranged
read, the headers and chunks are fetched directly rather than through a block
cache. Both matter for a cloud-hosted file, where an eight-byte read through
fsspec otherwise pulls a whole block across the network.

Over a network each read is also a round trip, so on a ranged reader the walk
reads the headers it expects to need all at once (see :func:`_chunk_table`), and
the chunks the cutout needs are fetched together rather than one after another.

:func:`read_row_bands` reads several bands of rows at once, for several cutouts
from one file, decompressing each chunk once however many cutouts need it.

Everything here is best-effort: :func:`read_row_band` and :func:`read_row_bands`
return `None` whenever the fast path cannot be proven safe, and the caller falls
back to a normal (full-array) read.
"""

import struct
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .utils.utils import _redact_text

# Guard against walking a malformed block forever.
_MAX_CHUNKS = 1 << 20

# Each chunk is prefixed by asdf's 4-byte compressed length, and its lz4 payload
# starts with lz4's own 4-byte uncompressed length.
_CHUNK_HEADER_BYTES = 8

# How many chunk headers a ranged walk reads per round trip (the one it knows is real
# plus guesses at the ones after it), and how many wasted guesses it may make in all
# before it falls back to one header per round trip. Together they keep compressible
# data, whose chunk lengths vary and defeat the guess, to a few dozen 8-byte reads.
_HEADERS_PER_BATCH = 4
_WASTED_GUESS_BUDGET = 16


# How many times to try a remote ranged read, and the wait before the first retry
# (doubled for each later one). A retry sends the request to the original URL again, so
# a download service that redirects to a short-lived signed link issues a fresh link.
_REMOTE_READ_ATTEMPTS = 3
_REMOTE_RETRY_WAIT = 0.25

# HTTP statuses that will not change on a retry.
_FINAL_HTTP_STATUSES = frozenset({400, 401, 404, 405, 416})


def _with_retries(fetch):
    """
    Wrap ``fetch(start, end) -> bytes`` so that a failed remote read is tried again.

    A file that does not exist, or a request the server rejects outright, is not retried.
    Anything else, e.g. a timeout, a dropped connection or an expired signed redirect
    (403), gets up to `_REMOTE_READ_ATTEMPTS` tries in all.
    """

    def fetch_with_retries(*args, **kwargs):
        for attempt in range(_REMOTE_READ_ATTEMPTS):
            try:
                return fetch(*args, **kwargs)
            except FileNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                final = getattr(exc, "status", None) in _FINAL_HTTP_STATUSES
                if final or attempt == _REMOTE_READ_ATTEMPTS - 1:
                    raise
                time.sleep(_REMOTE_RETRY_WAIT * 2**attempt)

    return fetch_with_retries


class RemoteReadError(OSError):
    """
    A ranged read of a remote file failed.

    The partial reads raise this rather than returning None, because None tells the
    caller to read the array the ordinary way. For a remote file that means fetching the
    whole compressed block, which is tens of megabytes, after a network error.
    """


def _read_block(array):
    """Return the ``asdf._block.reader.ReadBlock`` backing an unloaded array, or None."""
    callback = getattr(array, "_data_callback", None)
    if callback is None:
        return None
    read_blocks_ref = getattr(callback, "_read_blocks_ref", None)
    index = getattr(callback, "_index", None)
    if read_blocks_ref is None or index is None:
        return None
    read_blocks = read_blocks_ref()
    if read_blocks is None:
        return None
    try:
        return read_blocks[index]
    except (IndexError, KeyError, TypeError):
        return None


def _is_simple_2d_block_array(array) -> bool:
    """True if ``array`` is an unloaded 2-D, C-contiguous, unmasked ASDF block array."""
    if getattr(array, "_array", None) is not None:
        return False  # already in memory; nothing to save
    if getattr(array, "_mask", None) is not None:
        return False
    if getattr(array, "_strides", None) is not None:
        return False
    if getattr(array, "_offset", None):
        return False
    # asdf records order "A" (any) for ordinary C-contiguous blocks.
    if getattr(array, "_order", "C") not in (None, "A", "C"):
        return False
    shape = getattr(array, "_shape", None)
    if shape is None or len(shape) != 2:
        return False
    return all(isinstance(dim, (int, np.integer)) for dim in shape)


class _RangedReader:
    """
    Read byte ranges of one file straight from its filesystem.

    Calling it reads one range. :meth:`read_many` reads several, concurrently where
    the filesystem supports it (s3fs and fsspec's HTTP filesystem do), so that a batch
    of reads costs one network round trip rather than one each.
    """

    def __init__(self, filesystem, path, cached_range=None):
        self._filesystem = filesystem
        self._path = path
        self._cat_file = _with_retries(filesystem.cat_file)
        # Network errors from reads that failed, including retries.
        self.errors: List[BaseException] = []
        # Optional ``f(start, end) -> bytes | None`` serving ranges the open file has
        # already fetched, such as the first block header right after the ASDF tree.
        self._cached_range = cached_range

    def _from_cache(self, offset: int, length: int) -> Optional[bytes]:
        if self._cached_range is None:
            return None
        try:
            data = self._cached_range(offset, offset + length)
        except Exception:  # noqa: BLE001
            return None
        return data if data is not None and len(data) == length else None

    def __call__(self, offset: int, length: int):
        data = self._from_cache(offset, length)
        if data is not None:
            return data
        try:
            return self._cat_file(self._path, start=offset, end=offset + length)
        except Exception as exc:  # noqa: BLE001
            self.errors.append(exc)
            raise RemoteReadError(
                _redact_text(f"Could not read bytes {offset} to {offset + length} of {self._path}: {exc}")
            ) from exc

    def read_many(self, ranges: Sequence[Tuple[int, int]]) -> List[Optional[bytes]]:
        """
        Read ``(offset, length)`` ranges together.

        A single range is read like a plain call, errors included. In a batch, a range
        that could not be read comes back as None.
        """
        if len(ranges) == 1:
            offset, length = ranges[0]
            return [self(offset, length)]
        results: List[Optional[bytes]] = [self._from_cache(offset, length) for offset, length in ranges]
        missing = [i for i, data in enumerate(results) if data is None]
        if missing:
            try:
                fetched = self._filesystem.cat_ranges(
                    [self._path] * len(missing),
                    [ranges[i][0] for i in missing],
                    [ranges[i][0] + ranges[i][1] for i in missing],
                )
            except Exception:  # noqa: BLE001 - a filesystem without batched reads
                fetched = []
                for i in missing:
                    offset, length = ranges[i]
                    try:
                        fetched.append(self._filesystem.cat_file(self._path, start=offset, end=offset + length))
                    except Exception as exc:  # noqa: BLE001
                        fetched.append(exc)
            for i, data in zip(missing, fetched):
                if isinstance(data, BaseException):
                    # Try a failed range again on its own, with retries.
                    offset, length = ranges[i]
                    try:
                        data = self._cat_file(self._path, start=offset, end=offset + length)
                    except Exception as exc:  # noqa: BLE001
                        self.errors.append(exc)
                        data = None
                results[i] = data
        return results


def _ranged_reader(file_handle) -> Optional[_RangedReader]:
    """
    Return a reader fetching byte ranges straight from the store, or None.

    A remote file reached through fsspec serves every read out of a block cache, so
    an eight-byte read of a chunk header drags a whole block across the network, and
    the headers sit megabytes apart. Where the underlying filesystem can serve a
    ranged read directly, use that instead and fetch exactly the bytes needed.
    Returns None for a plain local file, which has nothing to gain here.
    """
    raw_file = getattr(file_handle, "_fd", None)
    filesystem = getattr(raw_file, "fs", None)
    path = getattr(raw_file, "path", None)
    if filesystem is None or path is None:
        return None
    if getattr(filesystem, "cat_file", None) is None:
        return None
    # astrocut's cloud cache (see asdf_cutout._cloud_cache_type) can say whether it
    # already holds a range, which saves a round trip for anything near the start.
    cached_range = getattr(getattr(raw_file, "cache", None), "astrocut_cached_range", None)
    return _RangedReader(filesystem, path, cached_range)


def _read_at(file_handle, ranged_read, offset: int, length: int):
    """Read ``length`` bytes at ``offset``, by ranged read if one is available."""
    if ranged_read is not None:
        return ranged_read(offset, length)
    file_handle.seek(offset)
    return file_handle.read(length)


def _parse_chunk_header(raw) -> Optional[Tuple[int, int]]:
    """Return ``(compressed_length, uncompressed_length)`` from a chunk header, or None."""
    if raw is None or len(raw) != _CHUNK_HEADER_BYTES:
        return None
    # Big-endian compressed length written by asdf, then lz4.block's own
    # little-endian uncompressed length (store_size=True).
    (compressed_length,) = struct.unpack("!I", raw[:4])
    (uncompressed_length,) = struct.unpack("<I", raw[4:])
    if compressed_length <= 4 or uncompressed_length == 0:
        return None
    return compressed_length, uncompressed_length


def _chunk_table(
    file_handle, ranged_read, data_offset: int, used_size: int, data_size: int, stop_byte: int
) -> Optional[List[Tuple[int, int, int]]]:
    """
    Walk an lz4 block's chunk headers without decompressing anything.

    The walk stops as soon as the chunks seen so far cover ``stop_byte``, so a cutout
    near the top of an array never pays for the headers below it.

    Each header's position follows from the length in the header before it, so read
    one at a time the walk costs one network round trip per chunk. On a ranged reader
    it instead guesses that the next few chunks compress to the largest length seen
    so far -- in a noisy image most chunks barely compress, so most share that length
    exactly -- and reads the guessed headers together in one round trip. A guessed
    header is used only if the chain of real lengths lands exactly on it; at the first
    miss the walk starts a new batch from the real position, which it always reads
    first. A wrong guess therefore costs one wasted eight-byte read, the total waste
    is capped, and the worst case is the one-at-a-time walk.

    Returns a list of ``(compressed_offset, compressed_length, uncompressed_length)``
    tuples covering the array up to at least ``stop_byte``, or `None` if the block
    does not have the expected layout.
    """
    table = []
    position = data_offset
    end = data_offset + used_size
    covered = 0
    batched = ranged_read is not None and hasattr(ranged_read, "read_many")
    stride = chunk_size = None  # largest header spacing and chunk size seen, for guessing
    wasted = 0
    while position < end and covered < stop_byte:
        guesses = [position]
        if batched and stride is not None and wasted < _WASTED_GUESS_BUDGET:
            still_needed = -(-(stop_byte - covered) // chunk_size)  # ceiling division
            for k in range(1, min(still_needed, _HEADERS_PER_BATCH)):
                guess = position + k * stride
                if guess + _CHUNK_HEADER_BYTES > end:
                    break
                guesses.append(guess)
        if len(guesses) > 1:
            headers = ranged_read.read_many([(guess, _CHUNK_HEADER_BYTES) for guess in guesses])
        else:
            headers = [_read_at(file_handle, ranged_read, position, _CHUNK_HEADER_BYTES)]

        used = 0
        for guess, raw in zip(guesses, headers):
            if guess != position:
                break  # the chain did not land on this guess; start a new batch from here
            parsed = _parse_chunk_header(raw)
            if parsed is None:
                if used > 0 and raw is None:
                    break  # a failed speculative read; retry it as the first read of the next batch
                return None
            used += 1
            compressed_length, uncompressed_length = parsed
            covered += uncompressed_length
            if covered > data_size:
                return None
            table.append((position + 4, compressed_length, uncompressed_length))
            position += 4 + compressed_length
            if position > end or len(table) > _MAX_CHUNKS:
                return None
            stride = max(stride or 0, 4 + compressed_length)
            chunk_size = max(chunk_size or 0, uncompressed_length)
            if covered >= stop_byte:
                break
        wasted += len(guesses) - used
    if covered < stop_byte:
        return None
    return table


class _Lz4Block:
    """Where an unloaded lz4-compressed 2-D ASDF array lives in its file, and its layout."""

    def __init__(self, file_handle, data_offset, used_size, data_size, shape, dtype):
        self.file_handle = file_handle
        self.data_offset = data_offset
        self.used_size = used_size
        self.data_size = data_size
        self.shape = shape
        self.dtype = dtype
        self.row_bytes = shape[1] * dtype.itemsize


def _lz4_block(array) -> Optional[_Lz4Block]:
    """Return the location and layout of ``array`` if its rows can be read in pieces, else None."""
    if not _is_simple_2d_block_array(array):
        return None

    try:
        from asdf import _compression as asdf_compression
        from asdf import constants as asdf_constants
    except ImportError:
        return None

    block = _read_block(array)
    if block is None or getattr(block, "validate_checksum", False):
        return None

    try:
        header = block.header
        data_offset = block.data_offset
        file_handle = block._fd()
    except Exception:  # noqa: BLE001 - any asdf-internal surprise means "fall back"
        return None
    if file_handle is None or data_offset is None:
        return None
    try:
        if file_handle.is_closed() or not file_handle.seekable():
            return None
    except Exception:  # noqa: BLE001
        return None

    if header.get("flags", 0) & asdf_constants.BLOCK_FLAG_STREAMED:
        return None
    try:
        compression = asdf_compression.validate(header["compression"])
    except Exception:  # noqa: BLE001
        return None
    if compression not in ("lz4", b"lz4"):
        return None

    shape = (int(array._shape[0]), int(array._shape[1]))
    dtype = np.dtype(array._dtype)
    if shape[0] * shape[1] * dtype.itemsize != header["data_size"]:
        return None
    return _Lz4Block(file_handle, data_offset, header["used_size"], header["data_size"], shape, dtype)


def _read_byte_ranges(block: _Lz4Block, ranges: Sequence[Tuple[int, int]], out_bytes: np.ndarray, base: int) -> bool:
    """
    Decompress the chunks that overlap ``ranges`` of the uncompressed array.

    ``ranges`` are sorted, disjoint, half-open ``(first_byte, last_byte)`` ranges of the
    uncompressed array. Byte ``b`` of the array is written to ``out_bytes[b - base]``.
    Each chunk is decompressed at most once, however many ranges it overlaps.

    Returns True if every byte in ``ranges`` was written, False if the fast path does
    not apply (``out_bytes`` may then have been partly written). Raises `RemoteReadError`
    instead of returning False if a read of a remote file failed.
    """
    try:
        import lz4.block
    except ImportError:
        return False

    file_handle = block.file_handle
    last_byte = ranges[-1][1]
    ranged_read = _ranged_reader(file_handle)
    position = file_handle.tell()

    def give_up() -> bool:
        """False, so the caller reads the array normally, unless a remote read failed."""
        if ranged_read is not None and ranged_read.errors:
            error = ranged_read.errors[-1]
            raise RemoteReadError(_redact_text(f"Could not read the compressed chunks: {error}")) from error
        return False

    try:
        table = _chunk_table(file_handle, ranged_read, block.data_offset, block.used_size, block.data_size, last_byte)
        if table is None:
            return give_up()

        # (compressed offset, compressed length, uncompressed length, uncompressed start)
        # of every chunk that overlaps one of the ranges.
        needed = []
        chunk_start = 0
        k = 0  # the first range that does not end before the current chunk
        for compressed_offset, compressed_length, uncompressed_length in table:
            chunk_end = chunk_start + uncompressed_length
            while k < len(ranges) and ranges[k][1] <= chunk_start:
                k += 1
            if k == len(ranges):
                break
            if ranges[k][0] < chunk_end:
                needed.append((compressed_offset, compressed_length, uncompressed_length, chunk_start))
            chunk_start = chunk_end
        if not needed:
            return False

        if ranged_read is not None:
            # Fetch every chunk at once; over a network that is one round trip, not one each.
            fetched = ranged_read.read_many([(offset, length) for offset, length, _, _ in needed])
        else:
            # A local file: read each chunk only when it is decompressed, to hold one at a time.
            fetched = (_read_at(file_handle, None, offset, length) for offset, length, _, _ in needed)

        # Decompress each chunk and copy just its overlap with the ranges straight into the output.
        for (_, compressed_length, uncompressed_length, chunk_start), compressed in zip(needed, fetched):
            if compressed is None or len(compressed) != compressed_length:
                return give_up()
            raw = lz4.block.decompress(compressed)
            if len(raw) != uncompressed_length:
                return False
            chunk_end = chunk_start + uncompressed_length
            for first_byte, stop_byte in ranges:
                low = max(chunk_start, first_byte)
                high = min(chunk_end, stop_byte)
                if low < high:
                    out_bytes[low - base : high - base] = np.frombuffer(
                        raw, dtype=np.uint8, count=high - low, offset=low - chunk_start
                    )
        if chunk_end < last_byte:
            return False  # the chunks ran out before the last row
    except RemoteReadError:
        raise
    except Exception:  # noqa: BLE001
        return give_up()
    finally:
        try:
            file_handle.seek(position)
        except Exception:  # noqa: BLE001
            pass
    return True


def read_row_band(array, row_start: int, row_stop: int, out: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """
    Read rows ``[row_start, row_stop)`` of an ASDF array without decompressing the rest.

    Parameters
    ----------
    array : `asdf.tags.core.ndarray.NDArrayType`
        An unloaded 2-D array backed by an lz4-compressed internal ASDF block.
    row_start, row_stop : int
        Half-open range of rows to read.
    out : `~numpy.ndarray`, optional
        A C-contiguous, writeable array of shape ``(row_stop - row_start, n_columns)``
        and the array's dtype to read the rows into, e.g. the matching rows of a
        full-size buffer. A new array is allocated if not given. If the fast path
        does not apply, ``out`` may have been partly written.

    Returns
    -------
    band : `~numpy.ndarray` or None
        The requested rows (``out`` itself if it was given), or `None` if the fast
        path does not apply (in which case the caller should read the array normally).
    """
    if row_stop <= row_start:
        return None
    block = _lz4_block(array)
    if block is None or not (0 <= row_start < row_stop <= block.shape[0]):
        return None

    band_shape = (row_stop - row_start, block.shape[1])
    if out is None:
        out = np.empty(band_shape, dtype=block.dtype)
    elif out.shape != band_shape or out.dtype != block.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        return None

    first_byte = row_start * block.row_bytes
    ranges = [(first_byte, row_stop * block.row_bytes)]
    if not _read_byte_ranges(block, ranges, out.reshape(-1).view(np.uint8), base=first_byte):
        return None
    return out


def read_row_bands(array, bands: Sequence[Tuple[int, int]], out: np.ndarray) -> Optional[np.ndarray]:
    """
    Read several bands of rows of an ASDF array into a full-size array.

    Several cutouts from one file need several bands of rows, which may share chunks.
    The chunk headers are walked once, and each chunk is decompressed once.

    Parameters
    ----------
    array : `asdf.tags.core.ndarray.NDArrayType`
        An unloaded 2-D array backed by an lz4-compressed internal ASDF block.
    bands : sequence of (int, int)
        Half-open ``(row_start, row_stop)`` ranges of rows to read. They may overlap.
    out : `~numpy.ndarray`
        A C-contiguous, writeable array of the same shape and dtype as ``array``. Only
        the rows in ``bands`` are written; the rest of ``out`` is left untouched, so an
        uninitialized `numpy.empty` array costs no memory outside those rows.

    Returns
    -------
    out : `~numpy.ndarray` or None
        ``out``, or `None` if the fast path does not apply (in which case the caller
        should read the array normally, and ``out`` may have been partly written).
    """
    block = _lz4_block(array)
    if block is None:
        return None
    if out.shape != block.shape or out.dtype != block.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        return None

    rows = sorted((int(start), int(stop)) for start, stop in bands if stop > start)
    if not rows or rows[0][0] < 0 or max(stop for _, stop in rows) > block.shape[0]:
        return None
    merged = [list(rows[0])]
    for start, stop in rows[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])

    ranges = [(start * block.row_bytes, stop * block.row_bytes) for start, stop in merged]
    if not _read_byte_ranges(block, ranges, out.reshape(-1).view(np.uint8), base=0):
        return None
    return out
