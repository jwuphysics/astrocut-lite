import asdf
import numpy as np
import pytest
from astropy import coordinates as coord
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.modeling import models
from gwcs import coordinate_frames
from gwcs import wcs as gwcs_wcs

from astrocut.asdf_cutout import ASDFCutout
from astrocut.asdf_partial_read import (
    _WASTED_GUESS_BUDGET,
    _chunk_table,
    _ranged_reader,
    _RangedReader,
    _read_block,
    read_row_band,
    read_row_bands,
)

# Large enough that the array spans several of asdf's 4 MiB lz4 chunks.
NROWS = 1600
NCOLS = 1200


@pytest.fixture()
def lz4_array(tmp_path):
    """Write an lz4-compressed ASDF file and yield (open file, array, reference copy)."""
    rng = np.random.default_rng(42)
    # Random data so lz4 cannot collapse the array into a single tiny chunk.
    data = rng.random((NROWS, NCOLS), dtype=np.float32)
    path = tmp_path / "lz4.asdf"
    asdf.AsdfFile({"data": data}).write_to(path, all_array_compression="lz4")

    with asdf.open(path) as af:
        yield af, data


def test_read_row_band_matches_full_array(lz4_array):
    """Every row band read from the file matches the corresponding rows of the original."""
    af, reference = lz4_array
    for start, stop in [(0, 1), (0, 10), (700, 800), (NROWS - 1, NROWS), (0, NROWS), (1023, 1027)]:
        band = read_row_band(af.tree["data"], start, stop)
        assert band is not None, f"fast path unexpectedly unavailable for rows {start}:{stop}"
        assert band.shape == (stop - start, NCOLS)
        assert band.dtype == reference.dtype
        np.testing.assert_array_equal(band, reference[start:stop])


def test_read_row_band_leaves_array_unloaded(lz4_array):
    """Reading a band does not force the whole array into memory."""
    af, _ = lz4_array
    array = af.tree["data"]
    assert read_row_band(array, 100, 120) is not None
    assert array._array is None


def test_chunk_walk_stops_at_the_last_needed_row(lz4_array):
    """The walk reads only as many chunk headers as the requested rows need."""
    af, reference = lz4_array
    array = af.tree["data"]
    block = _read_block(array)
    header = block.header
    row_bytes = NCOLS * reference.dtype.itemsize
    data_size = header["data_size"]

    def entries(row_stop):
        table = _chunk_table(block._fd(), None, block.data_offset, header["used_size"], data_size, row_stop * row_bytes)
        assert table is not None
        return len(table)

    first_rows = entries(10)
    all_rows = entries(NROWS)
    assert first_rows == 1
    assert all_rows > first_rows


def test_ranged_reader_is_absent_for_local_files(lz4_array):
    """A plain local file has nothing to gain from ranged reads, so it takes the seek path."""
    af, _ = lz4_array
    assert _ranged_reader(_read_block(af.tree["data"])._fd()) is None


# Enough rows for six chunks, so that a walk has something to batch.
MANY_ROWS = 4400


@pytest.fixture()
def many_chunks(tmp_path):
    """An lz4-compressed array of noise spanning six chunks: (open file, reference copy)."""
    data = np.random.default_rng(13).random((MANY_ROWS, NCOLS), dtype=np.float32)
    path = tmp_path / "many.asdf"
    asdf.AsdfFile({"data": data}).write_to(path, all_array_compression="lz4")
    with asdf.open(path) as af:
        yield af, data


class _CountingReader:
    """A ranged reader over a local file that records how many reads each round trip made."""

    def __init__(self, file_handle):
        self._file = file_handle
        self.round_trips = []

    def _read(self, offset, length):
        self._file.seek(offset)
        return self._file.read(length)

    def __call__(self, offset, length):
        self.round_trips.append(1)
        return self._read(offset, length)

    def read_many(self, ranges):
        self.round_trips.append(len(ranges))
        return [self._read(offset, length) for offset, length in ranges]


def _walk(block, reader, stop_byte):
    header = block.header
    return _chunk_table(block._fd(), reader, block.data_offset, header["used_size"], header["data_size"], stop_byte)


def test_batched_walk_matches_the_sequential_walk(many_chunks):
    """Reading guessed headers in batches finds exactly the chunks the plain walk finds, in fewer round trips."""
    af, reference = many_chunks
    block = _read_block(af.tree["data"])
    row_bytes = NCOLS * reference.dtype.itemsize
    for stop_row in (1, 900, 2500, MANY_ROWS):
        reader = _CountingReader(block._fd())
        expected = _walk(block, None, stop_row * row_bytes)
        assert _walk(block, reader, stop_row * row_bytes) == expected
        if len(expected) > 2:
            # Noise barely compresses, so the chunk lengths repeat and the guesses land.
            assert len(reader.round_trips) < len(expected)
    assert len(expected) == 6


def test_batched_walk_with_irregular_chunks(tmp_path):
    """Chunks of uneven length defeat the guesses but not the walk, and the wasted reads stay bounded."""
    rng = np.random.default_rng(3)
    data = rng.random((MANY_ROWS, NCOLS), dtype=np.float32)
    # A run of zeros of a different length in each chunk makes each compress to a different size.
    rows_per_chunk = (4 << 20) // (NCOLS * 4)
    for i in range(MANY_ROWS // rows_per_chunk):
        data[i * rows_per_chunk + 100 : i * rows_per_chunk + 100 + 40 * (i + 1)] = 0
    path = tmp_path / "irregular.asdf"
    asdf.AsdfFile({"data": data}).write_to(path, all_array_compression="lz4")

    with asdf.open(path) as af:
        block = _read_block(af.tree["data"])
        expected = _walk(block, None, block.header["data_size"])
        assert len({length for _, length, _ in expected}) > 2  # the lengths really do vary
        reader = _CountingReader(block._fd())
        assert _walk(block, reader, block.header["data_size"]) == expected
        assert sum(reader.round_trips) <= len(expected) + _WASTED_GUESS_BUDGET


def test_read_row_band_into_out(lz4_array):
    """Rows can be read straight into a slice of a larger buffer; a mismatched buffer is refused."""
    af, reference = lz4_array
    buffer = np.zeros((NROWS, NCOLS), dtype=reference.dtype)
    assert read_row_band(af.tree["data"], 690, 810, out=buffer[690:810]) is not None
    np.testing.assert_array_equal(buffer[690:810], reference[690:810])
    assert not buffer[:690].any() and not buffer[810:].any()  # nothing outside the rows was touched

    assert read_row_band(af.tree["data"], 0, 10, out=np.empty((11, NCOLS), dtype=reference.dtype)) is None
    assert read_row_band(af.tree["data"], 0, 10, out=np.empty((10, NCOLS), dtype=np.float64)) is None


def test_read_row_band_through_fsspec(tmp_path):
    """A file opened through fsspec takes the ranged, batched path and gives the same rows."""
    fsspec = pytest.importorskip("fsspec")
    rng = np.random.default_rng(5)
    data = rng.random((NROWS, NCOLS), dtype=np.float32)
    local = tmp_path / "remote.asdf"
    asdf.AsdfFile({"data": data}).write_to(local, all_array_compression="lz4")
    memory = fsspec.filesystem("memory")
    memory.pipe("/astrocut-test/remote.asdf", local.read_bytes())
    try:
        with fsspec.open("memory://astrocut-test/remote.asdf", mode="rb") as handle:
            with asdf.open(handle) as af:
                array = af.tree["data"]
                assert _ranged_reader(_read_block(array)._fd()) is not None
                for start, stop in [(0, 5), (700, 800), (1023, 1027), (NROWS - 3, NROWS)]:
                    band = read_row_band(array, start, stop)
                    assert band is not None
                    np.testing.assert_array_equal(band, data[start:stop])
    finally:
        memory.rm("/astrocut-test", recursive=True)


def test_ranged_reader_serves_cached_ranges_without_fetching():
    """Ranges the open file already holds are not fetched again; the rest are, in one batch."""
    content = bytes(range(256)) * 64

    class Filesystem:
        def __init__(self):
            self.single, self.batches = [], []

        def cat_file(self, path, start, end):
            self.single.append((start, end))
            return content[start:end]

        def cat_ranges(self, paths, starts, ends):
            self.batches.append(list(zip(starts, ends)))
            return [content[a:b] for a, b in zip(starts, ends)]

    def cached(start, end):
        return content[start:end] if end <= 1000 else None

    fs = Filesystem()
    reader = _RangedReader(fs, "file", cached_range=cached)
    assert reader(10, 8) == content[10:18]
    assert reader.read_many([(20, 8), (2000, 8), (900, 8), (3000, 8)]) == [
        content[20:28],
        content[2000:2008],
        content[900:908],
        content[3000:3008],
    ]
    assert reader(5000, 8) == content[5000:5008]
    assert fs.single == [(5000, 5008)]
    assert fs.batches == [[(2000, 2008), (3000, 3008)]]


def test_read_row_band_rejects_bad_ranges(lz4_array):
    """Empty and out-of-bounds row ranges fall back instead of returning garbage."""
    af, _ = lz4_array
    array = af.tree["data"]
    assert read_row_band(array, 50, 50) is None
    assert read_row_band(array, 50, 40) is None
    assert read_row_band(array, -1, 10) is None
    assert read_row_band(array, 0, NROWS + 1) is None


def test_read_row_band_falls_back(tmp_path):
    """Uncompressed blocks, non-2D arrays and plain ndarrays all take the slow path."""
    data = np.arange(200 * 100, dtype=np.float32).reshape(200, 100)
    cube = np.zeros((2, 50, 50), dtype=np.float32)

    path = tmp_path / "plain.asdf"
    asdf.AsdfFile({"data": data, "cube": cube}).write_to(path)
    with asdf.open(path) as af:
        assert read_row_band(af.tree["data"], 0, 10) is None  # not compressed
        assert read_row_band(af.tree["cube"], 0, 1) is None  # not 2-D

    assert read_row_band(data, 0, 10) is None  # a plain ndarray, not an ASDF block


def _roman_file(path, data, compression=None):
    """Write a minimal Roman-like ASDF file with a GWCS."""
    ny, nx = data.shape
    det2sky = (
        (models.Shift(-nx / 2) & models.Shift(-ny / 2))
        | (models.Scale(0.1 / 3600.0) & models.Scale(0.1 / 3600.0))
        | models.Pix2Sky_TAN()
        | models.RotateNative2Celestial(30.0, 45.0, 180.0)
    )
    detector = coordinate_frames.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    sky = coordinate_frames.CelestialFrame(reference_frame=coord.ICRS(), name="world", unit=(u.deg, u.deg))
    wcsobj = gwcs_wcs.WCS([(detector, det2sky), (sky, None)])
    wcsobj.bounding_box = ((0, nx), (0, ny))

    tree = {"roman": {"meta": {"wcs": wcsobj}, "data": data}}
    asdf.AsdfFile(tree).write_to(path, all_array_compression=compression)
    return wcsobj


@pytest.fixture()
def partial_reads(monkeypatch):
    """Record whether the partial-read fast path actually engaged."""
    from astrocut import asdf_cutout

    outcomes = []
    original = asdf_cutout.read_row_bands

    def recording(array, bands, out):
        result = original(array, bands, out)
        outcomes.append(result is not None)
        return result

    monkeypatch.setattr(asdf_cutout, "read_row_bands", recording)
    return outcomes


def test_cutout_identical_with_and_without_compression(tmp_path, partial_reads):
    """A cutout of an lz4-compressed file matches the same cutout of an uncompressed one."""
    rng = np.random.default_rng(7)
    data = rng.random((NROWS, NROWS), dtype=np.float32)

    plain = tmp_path / "plain_roman.asdf"
    packed = tmp_path / "lz4_roman.asdf"
    wcsobj = _roman_file(plain, data)
    _roman_file(packed, data, compression="lz4")

    center = SkyCoord(*wcsobj(NROWS / 2, NROWS / 2), unit="deg")
    for size in (25, 101, (30, 90)):
        from_plain = ASDFCutout([plain], center, cutout_size=size, lite=True)
        from_packed = ASDFCutout([packed], center, cutout_size=size, lite=True)
        plain_cutout, packed_cutout = from_plain.cutouts["cutout"][0], from_packed.cutouts["cutout"][0]
        np.testing.assert_array_equal(plain_cutout.data, packed_cutout.data)
        assert plain_cutout.slices_original == packed_cutout.slices_original

    # The compressed file must have taken the fast path, the uncompressed one must not.
    assert partial_reads.count(True) == 3
    assert partial_reads.count(False) == 3


def test_cutout_off_the_edge_with_compression(tmp_path):
    """A cutout that runs past the edge of a compressed image is filled the same way."""
    rng = np.random.default_rng(11)
    data = rng.random((NROWS, NROWS), dtype=np.float32)

    plain = tmp_path / "plain_edge.asdf"
    packed = tmp_path / "lz4_edge.asdf"
    wcsobj = _roman_file(plain, data)
    _roman_file(packed, data, compression="lz4")

    corner = SkyCoord(*wcsobj(20, 20), unit="deg")
    from_plain = ASDFCutout([plain], corner, cutout_size=200, lite=True)
    from_packed = ASDFCutout([packed], corner, cutout_size=200, lite=True)
    packed_cutout = from_packed.cutouts["cutout"][0]
    assert np.isnan(packed_cutout.data).any()  # the fill path was exercised
    np.testing.assert_array_equal(from_plain.cutouts["cutout"][0].data, packed_cutout.data)


def test_read_row_bands_matches_full_array(many_chunks, monkeypatch):
    """Overlapping and separate bands are read into a full-size array, each chunk decompressed once."""
    import lz4.block

    af, reference = many_chunks
    decompressed = []
    original = lz4.block.decompress

    def counting(data, *args, **kwargs):
        decompressed.append(len(data))
        return original(data, *args, **kwargs)

    monkeypatch.setattr(lz4.block, "decompress", counting)
    bands = [(10, 60), (40, 120), (1000, 1100), (1090, 1300), (MANY_ROWS - 5, MANY_ROWS)]
    out = np.zeros((MANY_ROWS, NCOLS), dtype=reference.dtype)
    assert read_row_bands(af.tree["data"], bands, out) is out

    wanted = np.zeros(MANY_ROWS, dtype=bool)
    for start, stop in bands:
        wanted[start:stop] = True
    np.testing.assert_array_equal(out[wanted], reference[wanted])
    assert not out[~wanted].any()  # nothing outside the bands was written

    # Rows 10 to 120 sit in the first chunk, 1000 to 1300 in the second, the last rows in the sixth.
    assert len(decompressed) == 3
    assert af.tree["data"]._array is None  # the array itself was never loaded


def test_read_row_bands_refuses_bad_input(lz4_array):
    """Bands outside the array, or an output of the wrong shape or dtype, take the slow path."""
    af, reference = lz4_array
    full = np.empty((NROWS, NCOLS), dtype=reference.dtype)
    assert read_row_bands(af.tree["data"], [(0, NROWS + 1)], full) is None
    assert read_row_bands(af.tree["data"], [(-1, 5)], full) is None
    assert read_row_bands(af.tree["data"], [], full) is None
    assert read_row_bands(af.tree["data"], [(0, 10)], full[:10]) is None
    assert read_row_bands(af.tree["data"], [(0, 10)], np.empty((NROWS, NCOLS), dtype=np.float64)) is None


def test_cutouts_at_several_coordinates(tmp_path, partial_reads):
    """Several cutouts from one compressed file match the uncompressed file, from one partial read."""
    rng = np.random.default_rng(17)
    data = rng.random((NROWS, NROWS), dtype=np.float32)

    plain = tmp_path / "plain_multi.asdf"
    packed = tmp_path / "lz4_multi.asdf"
    wcsobj = _roman_file(plain, data)
    _roman_file(packed, data, compression="lz4")

    # Two cutouts share a chunk, one sits in another chunk, one runs off the edge.
    pixels = [(800, 100), (830, 160), (400, 1400), (5, 900)]
    coords = [SkyCoord(*wcsobj(x, y), unit="deg") for x, y in pixels]
    from_plain = ASDFCutout([plain], coords, cutout_size=51, lite=True)
    from_packed = ASDFCutout([packed], coords, cutout_size=51, lite=True)

    assert len(from_packed.cutouts) == len(pixels)
    for plain_cutout, packed_cutout in zip(from_plain.cutouts["cutout"], from_packed.cutouts["cutout"]):
        np.testing.assert_array_equal(plain_cutout.data, packed_cutout.data)
        assert plain_cutout.slices_original == packed_cutout.slices_original
    assert partial_reads == [False, True]  # one call per file; only the compressed file takes the fast path
