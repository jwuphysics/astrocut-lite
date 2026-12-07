import asyncio
import contextvars
import random
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import asdf
import astropy.units as u
import gwcs
import numpy as np
from asdf.tags.core.ndarray import NDArrayType
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.modeling import models
from astropy.nddata.utils import Cutout2D, NoOverlapError
from astropy.table import Table
from astropy.units import Quantity
from astropy.utils.decorators import deprecated_renamed_argument
from astropy.wcs import WCS
from packaging.version import Version
from PIL.Image import Image
from s3path import S3Path

from . import __version__, log
from .asdf_partial_read import RemoteReadError, _with_retries, read_row_bands
from .exceptions import DataWarning, InputWarning, InvalidInputError, InvalidQueryError, ModuleWarning
from .image_cutout import ImageCutout
from .utils.utils import _input_name, _input_stem, _is_http_url, _redact_url

# The most cloud-hosted input files a lite cutout reads at once.
_MAX_CONCURRENT_CLOUD_FILES = 8

# How far the linear FITS WCS of a cutout may drift from the GWCS across the cutout
# before astrocut fits a polynomial approximation instead. gwcs' own fit targets 0.25 pixels.
LINEAR_WCS_TOLERANCE_PIXELS = 0.05


def _is_cloud_file(file) -> bool:
    """True if ``file`` names a remote object (S3 URI, S3Path, or HTTP(S) URL) rather than a local file."""
    return (isinstance(file, str) and file.startswith("s3://")) or isinstance(file, S3Path) or _is_http_url(file)


# HTTP statuses that mean "try again shortly" (rate limiting, a busy or restarting
# server), how often to retry them, and the longest single wait.
_HTTP_RETRY_STATUSES = frozenset({429, 502, 503, 504})
_HTTP_RETRIES = 5
_HTTP_MAX_RETRY_WAIT = 30.0


async def _http_retry_middleware(request, handler):
    """
    aiohttp client middleware: retry a request that the server asks to be retried.

    Archives rate-limit bursts of requests, and a cutout of many files makes many small
    ranged reads in a few seconds. Waits follow the server's ``Retry-After`` header if it
    gives seconds, and otherwise grow from half a second, doubling each time, with jitter.
    """
    for attempt in range(_HTTP_RETRIES + 1):
        response = await handler(request)
        if response.status not in _HTTP_RETRY_STATUSES or attempt == _HTTP_RETRIES:
            return response
        retry_after = response.headers.get("Retry-After", "")
        wait = float(retry_after) if retry_after.isdigit() else 0.5 * 2**attempt
        wait = min(wait, _HTTP_MAX_RETRY_WAIT)
        response.release()
        log.debug("HTTP %s from %s; retrying in %.1f s", response.status, request.url.host, wait)
        await asyncio.sleep(wait * random.uniform(1.0, 1.25))
    return response  # not reached


def _http_get_client(**kwargs):
    """fsspec ``get_client`` hook: an aiohttp session that retries rate-limited requests."""
    from fsspec.implementations.http import get_client

    try:
        return get_client(middlewares=(_http_retry_middleware,), **kwargs)
    except TypeError:  # aiohttp before 3.12 has no client middlewares
        return get_client(**kwargs)


def _http_size(filesystem, url: str) -> Optional[int]:
    """
    Return the size of the file at ``url`` from a one-byte ranged GET, or None.

    fsspec learns the size of an HTTP file from a HEAD request. If the server refuses
    HEAD, fsspec falls back to a plain GET of the whole file, closed after the headers
    arrive. A one-byte ranged GET costs a single round trip on any server that supports
    ranged reads, which a cutout needs anyway, and never starts sending the file.
    """
    from fsspec.asyn import sync

    async def probe():
        session = await filesystem.set_session()
        kwargs = dict(filesystem.kwargs)
        headers = dict(kwargs.pop("headers", None) or {})
        headers["Range"] = "bytes=0-0"
        headers["Accept-Encoding"] = "identity"
        async with session.get(filesystem.encode_url(url), headers=headers, **kwargs) as response:
            if response.status != 206:
                return None
            content_range = response.headers.get("Content-Range", "")
            total = content_range.rpartition("/")[2]
            return int(total) if total.isdigit() else None

    try:
        return sync(filesystem.loop, probe)
    except Exception:  # noqa: BLE001 - fall back to fsspec's own size lookup
        return None


_VALIDATION_PATCH_LOCK = threading.Lock()
_validation_patch_state = {"depth": 0, "original": None}


def _skip_validation(*args, **kwargs):
    """Stand-in for `asdf.schema.validate` that validates nothing."""


@contextmanager
def skip_asdf_write_validation():
    """
    Temporarily stop asdf from validating trees against their schemas as it writes them.

    `asdf.yamlutil.dump_tree` always validates and offers no supported way to turn
    that off. For a cutout, the validation costs more than reading the data and making
    the cutout put together, and nearly all of it is spent checking a GWCS that came out
    of an input file that was already valid. Skipping it can only let an invalid tree go
    unreported. It cannot change what is written.

    The patch is process-wide while it is held, so an unrelated asdf write in another
    thread skips validation too. Nested uses are reference counted.
    """
    from asdf import yamlutil

    with _VALIDATION_PATCH_LOCK:
        if _validation_patch_state["depth"] == 0:
            _validation_patch_state["original"] = yamlutil.schema.validate
            yamlutil.schema.validate = _skip_validation
        _validation_patch_state["depth"] += 1
    try:
        yield
    finally:
        with _VALIDATION_PATCH_LOCK:
            _validation_patch_state["depth"] -= 1
            if _validation_patch_state["depth"] == 0:
                yamlutil.schema.validate = _validation_patch_state["original"]
                _validation_patch_state["original"] = None


_CLOUD_CACHE_NAME = "astrocut-asdf"

# How much of the start of a cloud-hosted ASDF file the cache fetches and keeps. A
# Roman WFI exposure's YAML tree and first block header end ~53 kB in; a larger tree
# costs one more request, served by the ordinary read-ahead.
_CLOUD_FIRST_BLOCK_BYTES = 256 * 1024

# How much of the end of the file the cache fetches alongside the start, for the block
# index there. A Roman WFI exposure's index and asdf's reads around it span ~6 kB.
_CLOUD_TAIL_BYTES = 64 * 1024


def _cloud_cache_type() -> str:
    """
    Return the name of the fsspec cache that cloud-hosted ASDF files are read through.

    The cache is fsspec's "bytes" read-ahead cache, except that it also keeps the two
    ends of the file. Opening an ASDF file reads the YAML tree from the start of the
    file, then the block index from the end, then the header of the first binary
    block, which sits just after the tree. A single read-ahead buffer is spent on the
    read at the end, so the start of the file was fetched a second time, a whole extra
    block-sized request; and the read at the end waited for the read at the start.

    Instead, the first read fetches the first `_CLOUD_FIRST_BLOCK_BYTES` (or the
    read-ahead size, if that is smaller) and, at the same time, the last
    `_CLOUD_TAIL_BYTES`, and keeps both. Every read that does not lie entirely inside
    one of them behaves exactly as it would with the "bytes" cache.

    The cache class is registered with fsspec on first use, so that importing
    astrocut does not import fsspec.
    """
    from fsspec import caching

    if _CLOUD_CACHE_NAME in caching.caches:
        return _CLOUD_CACHE_NAME

    class FirstBlockBytesCache(caching.BytesCache):
        name = _CLOUD_CACHE_NAME

        def __init__(self, blocksize, fetcher, size, **kwargs):
            # A failed read (a dropped connection, an expired signed redirect) is retried
            # from the original URL rather than failing the whole file.
            super().__init__(blocksize, _with_retries(fetcher), size, **kwargs)
            self._first_block = None
            self._first_block_size = min(blocksize or _CLOUD_FIRST_BLOCK_BYTES, _CLOUD_FIRST_BLOCK_BYTES, size)
            self._tail = None
            self._tail_start = max(self._first_block_size, size - _CLOUD_TAIL_BYTES)

        def _load_ends(self):
            if self._tail_start >= self.size:  # a small file: the first block is all of it
                self._first_block = self.fetcher(0, self._first_block_size)
                return
            # Fetch the end of the file while fetching the start, rather than after it.
            with ThreadPoolExecutor(max_workers=1) as pool:
                tail = pool.submit(self.fetcher, self._tail_start, self.size)
                self._first_block = self.fetcher(0, self._first_block_size)
                try:
                    self._tail = tail.result()
                except Exception:  # noqa: BLE001 - reads at the end will simply be fetched
                    self._tail = None

        def _fetch(self, start, end):
            start = 0 if start is None else start
            end = self.size if end is None else min(end, self.size)
            if start >= end:
                return b""
            if self._first_block is None:
                self._load_ends()
            cached = self.astrocut_cached_range(start, end)
            if cached is not None:
                return cached
            return super()._fetch(start, end)

        def astrocut_cached_range(self, start, end):
            """Bytes ``[start, end)`` if the kept ends of the file already hold them, else None."""
            if start < 0 or start >= end:
                return None
            if self._first_block is not None and end <= len(self._first_block):
                return self._first_block[start:end]
            if self._tail is not None and start >= self._tail_start and end <= self._tail_start + len(self._tail):
                return self._tail[start - self._tail_start : end - self._tail_start]
            return None

    try:
        caching.register_cache(FirstBlockBytesCache)
    except ValueError:  # registered by another thread in the meantime
        pass
    return _CLOUD_CACHE_NAME


class ASDFCutout(ImageCutout):
    """
    Class for creating cutouts from ASDF files.

    Parameters
    ----------
    input_files : list
        List of input image files.
    coordinates : str | `~astropy.coordinates.SkyCoord` | list
        Coordinates of the center of the cutout. You can pass a single coordinate or a list of coordinates.
    cutout_size : int | array | list | tuple | `~astropy.units.Quantity`
        Size of the cutout array.
    fill_value : int | float
        Value to fill the cutout with if the cutout is outside the image. Default is np.nan. If the input data array
        has an integer data type, the fill value will be converted to an integer (e.g., a fill value of 1.0 will be
        converted to 1). If the conversion fails, it will default to 0.
    key : str
        Optional, default None. Access key ID for S3 file system.
    secret : str
        Optional, default None. Secret access key for S3 file system.
    token : str
        Optional, default None. Security token for S3 file system.
    lite : bool
        Optional, default True. If True, the cutout will be created in "lite" mode,
        which means that it will only contain the data and an updated world coordinate system.
        If False, cutouts will be made from all arrays in the input file (e.g., data, error,
        uncertainty, variance, etc.) where the last two dimensions match the shape of the science data array.
        It also preserves all of the metadata from the input file.
    asdf_kwargs : dict, optional
        Keyword arguments passed to `asdf.open` when reading input files. By default,
        `memmap=True` is applied unless explicitly overridden.
    verbose : bool
        If True, log messages are printed to the console.
    allow_empty : bool
        Optional, default False. If True, retain cutouts whose pixels are all zero and/or NaN.
        These cutouts have ``empty=True`` in their ASDF metadata and ``EMPTY=True`` in the
        cutout extension header when written as FITS. The requested footprint must still
        overlap the image.
    storage_options : dict
        Optional, default None. Extra options for the fsspec filesystem that remote input
        files are opened with. For HTTP(S) URLs these go to `fsspec.implementations.http.HTTPFileSystem`,
        e.g. ``{"headers": {"Authorization": "token <MAST token>"}}``. For S3 they are added
        to the credentials above. They are never written into the cutouts.

    Attributes
    ----------
    cutouts : list
        The cutouts as a list of `astropy.nddata.Cutout2D` objects.
    cutouts_by_file : dict
        The cutouts as `astropy.nddata.Cutout2D` objects stored by input filename.
    fits_cutouts : list
        The cutouts as a list `astropy.io.fits.HDUList` objects.
    asdf_cutouts : list
        The cutouts as a list of `asdf.AsdfFile` objects.
    image_cutouts : list
        List of `~PIL.Image.Image` objects representing the cutouts.

    Methods
    -------
    cutout()
        Generate cutouts from a list of input images.
    write_as_fits(output_dir)
        Write the cutouts to disk or memory in FITS format.
    write_as_asdf(output_dir)
        Write the cutouts to disk or memory in ASDF format.
    """

    # Whether to validate input files against their ASDF schemas when opening them.
    # Off by default, as in asdf 6: it is more than half the cost of opening a Roman
    # exposure, and a cutout only reads the science array and its WCS.
    validate_on_read = False

    # Whether to validate the cutouts against ASDF schemas as they are written.
    # Off by default: astrocut assembles the output tree itself from data that was
    # already validated when the input file was written.
    validate_output = False

    def __init__(
        self,
        input_files: List[Union[str, Path, S3Path]],
        coordinates: Union[SkyCoord, str, List[Union[SkyCoord, str]]],
        cutout_size: Union[int, np.ndarray, Quantity, List[int], Tuple[int]] = 25,
        fill_value: Union[int, float] = np.nan,
        key: Optional[str] = None,
        secret: Optional[str] = None,
        token: Optional[str] = None,
        lite: Optional[bool] = True,
        asdf_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
        *,
        allow_empty: bool = False,
        storage_options: Optional[dict] = None,
    ):
        super().__init__(input_files, coordinates, cutout_size, fill_value, verbose=verbose)

        # Must be using Python 3.11 or higher to support stdatamodels and ASDF-in-FITS embedding
        self._py311_or_higher = sys.version_info >= (3, 11)
        self._asdf_in_fits = None  # Will be set to the asdf_in_fits module if available

        # Assign AWS credential attributes
        self._key = key
        self._secret = secret
        self._token = token
        self._storage_options = dict(storage_options or {})
        self._mission_kwd = "roman"

        # Store cutouts as a table
        self._cutouts = None  # Store Cutout2D objects
        self._asdf_cutouts = None  # Store ASDF objects
        self._fits_cutouts = None  # Store FITS objects
        self._asdf_trees = {}  # Store ASDF trees for each cutout
        self._lite = lite  # Flag for lite mode
        self._allow_empty = allow_empty  # Flag to retain cutouts with no data
        if asdf_kwargs is not None and not isinstance(asdf_kwargs, dict):
            raise InvalidInputError("asdf_kwargs must be a dictionary.")
        self._asdf_open_kwargs = dict(asdf_kwargs or {})
        self._asdf_open_kwargs.setdefault("memmap", True)
        self._primary_header_template = None  # Optional template for primary header keywords
        self._fill_value_cache = {}  # Cache for converted fill values based on input data types
        self._gwcs_to_fits_cache = {}  # Cache for converted GWCS to FITS WCS objects

        # Make cutouts
        self.cutout()

    @property
    def cutouts(self) -> Table:
        """
        Return the cutouts as an `astropy.table.Table` with columns for input file, coordinate, and the corresponding
        `astropy.nddata.Cutout2D` object.
        """
        if self._cutouts is not None:
            return self._cutouts

        self._cutouts = self.get_cutouts()
        return self._cutouts

    @property
    def asdf_cutouts(self) -> Table:
        """
        Return the cutouts as a `astropy.table.Table` with columns for input file, coordinate, and
        the corresponding `asdf.AsdfFile` object.
        """
        if self._asdf_cutouts is not None:
            return self._asdf_cutouts

        self._asdf_cutouts = self.get_asdf_cutouts()
        return self._asdf_cutouts

    @property
    def fits_cutouts(self) -> Table:
        """
        Return the cutouts as a `astropy.table.Table` with columns for input file, coordinate, and
        the corresponding `astropy.io.fits.HDUList` object.
        """
        if self._fits_cutouts is not None:
            return self._fits_cutouts

        self._fits_cutouts = self.get_fits_cutouts()
        return self._fits_cutouts

    def get_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Table:
        """
        Get the cutouts as an `astropy.table.Table` with columns for input file, coordinate, and the corresponding
        `astropy.nddata.Cutout2D` object.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Returns
        -------
        cutouts : `astropy.table.Table`
            Table with columns for input file, coordinate, and the corresponding `astropy.nddata.Cutout2D` object.
        """
        if self._cutouts is not None:
            # Filter existing cutouts by input_files and coordinates if provided
            return self._return_filtered_table(self._cutouts, input_files=input_files, coordinates=coordinates)

        return self._build_cutout_table(
            self.iter_cutouts(input_files=input_files, coordinates=coordinates),
        )

    def _return_filtered_table(
        self,
        table: Table,
        input_files: Optional[List[Union[str, Path, S3Path]]],
        coordinates: Optional[List[Union[SkyCoord, str]]],
    ) -> Table:
        """
        Return a filtered version of the input table based on the specified input files and coordinates.

        Parameters
        ----------
        table : `astropy.table.Table`
            The input table to filter.
        input_files : list, optional
            List of input image files to include in the output. If not specified, all input files will be included.
        coordinates : list, optional
            List of coordinates to include in the output. If not specified, all coordinates will be included.

        Returns
        -------
        filtered_table : `astropy.table.Table`
            The filtered table containing only the specified input files and coordinates.
        """
        files_to_include, coords_to_include = self._resolve_selection(input_files, coordinates)
        mask = np.ones(len(table), dtype=bool)

        if input_files is not None:
            mask &= np.isin(table["file"], files_to_include)

        if coordinates is not None:
            coord_keys = [coord.to_string(precision=8) for coord in table["coordinate"]]
            mask &= np.isin(coord_keys, coords_to_include)

        return table[mask]

    def iter_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Iterator[Tuple[str, SkyCoord, Cutout2D]]:
        """
        Yield base `~astropy.nddata.Cutout2D` cutouts lazily for selected file/coordinate pairs.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Yields
        ------
        tuple
            Tuples of (input file, coordinate, `astropy.nddata.Cutout2D`).
        """
        for file, coord in self.iter_file_coord_pairs(input_files=input_files, coordinates=coordinates):
            yield file, SkyCoord(coord, unit="deg"), self.cutouts_by_file[file][coord]

    def get_asdf_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Table:
        """
        Get the cutouts as an `astropy.table.Table` with columns for input file, coordinate,
        and the corresponding `asdf.AsdfFile` object.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Returns
        -------
        asdf_cutouts : `astropy.table.Table`
            Table with columns for input file, coordinate, and the corresponding `asdf.AsdfFile` object representing
            the cutout.
        """
        if self._asdf_cutouts is not None:
            return self._return_filtered_table(self._asdf_cutouts, input_files=input_files, coordinates=coordinates)

        return self._build_cutout_table(
            self.iter_asdf_cutouts(input_files=input_files, coordinates=coordinates),
        )

    def iter_asdf_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Iterator[Tuple[str, SkyCoord, asdf.AsdfFile]]:
        """
        Yield ASDF cutouts lazily for the selected file/coordinate pairs.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Yields
        ------
        tuple
            Tuples of (input file, coordinate, `asdf.AsdfFile`).
        """
        for row in self._return_filtered_table(self.cutouts, input_files=input_files, coordinates=coordinates):
            file = row["file"]
            coord_obj = row["coordinate"]
            cutout = row["cutout"]
            coord_key = coord_obj.to_string(precision=8)
            tree = self._asdf_trees[file][coord_key]

            af = asdf.AsdfFile(tree)
            ra, dec = coord_key.split()
            af.add_history_entry(
                f"Cutout of size {cutout.shape} at sky coordinates ({ra}, {dec})",
                software={
                    "name": "astrocut",
                    "author": "Space Telescope Science Institute",
                    "version": __version__,
                    "homepage": "https://astrocut.readthedocs.io/en/latest/",
                },
            )
            yield file, coord_obj, af

    def get_fits_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Table:
        """
        Get the cutouts as an `astropy.table.Table` with columns for input file, coordinate, and the
        corresponding `astropy.io.fits.HDUList` object.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Returns
        -------
        fits_cutouts : `astropy.table.Table`
            Table with columns for input file, coordinate, and the corresponding `astropy.io.fits.HDUList` object
            representing the cutout.
        """
        if self._fits_cutouts is not None:
            return self._return_filtered_table(self._fits_cutouts, input_files=input_files, coordinates=coordinates)

        return self._build_cutout_table(
            self.iter_fits_cutouts(input_files=input_files, coordinates=coordinates),
            object_cutout=True,
        )

    def iter_fits_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Iterator[Tuple[str, SkyCoord, fits.HDUList]]:
        """
        Yield FITS cutouts lazily for the selected file/coordinate pairs.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Yields
        ------
        tuple
            Tuples of (input file, coordinate, `astropy.io.fits.HDUList`).
        """
        self._check_asdf_in_fits_support()

        today_str = str(date.today())
        for row in self._return_filtered_table(self.cutouts, input_files=input_files, coordinates=coordinates):
            file = row["file"]
            coord_obj = row["coordinate"]
            cutout = row["cutout"]
            coord_key = coord_obj.to_string(precision=8)

            source_tree = self._asdf_trees[file][coord_key]
            # Build a metadata-only tree for FITS embedding without mutating cached ASDF trees.
            tree = {self._mission_kwd: {"meta": source_tree[self._mission_kwd]["meta"]}}

            ra, dec = coord_key.split()
            if self._primary_header_template is None:
                self._primary_header_template = fits.Header(
                    [
                        ("ORIGIN", "STScI/MAST"),
                        ("PROCVER", __version__),
                    ]
                )
            primary_header = self._primary_header_template.copy()
            primary_header["RA_OBJ"] = float(ra)
            primary_header["DEC_OBJ"] = float(dec)
            primary_header["DATE"] = today_str
            primary_hdu = fits.PrimaryHDU(header=primary_header)

            image_hdu = fits.ImageHDU(data=cutout.data, header=cutout.wcs.to_header(relax=True))
            image_hdu.header["ORIG_FLE"] = _redact_url(file)
            image_hdu.header["EXTNAME"] = "CUTOUT"
            if tree[self._mission_kwd]["meta"].get("empty", False):
                image_hdu.header["EMPTY"] = (True, "Indicates no data in cutout image.")
            hdul = fits.HDUList([primary_hdu, image_hdu])

            if self._asdf_in_fits is not None:
                with self._output_validation_context():
                    hdul = self._asdf_in_fits.to_hdulist(tree, hdul)

            yield file, coord_obj, hdul

    def _check_asdf_in_fits_support(self):
        """
        Check if the `stdatamodels` package is available and meets the version requirement for ASDF-in-FITS embedding.
        """
        if self._asdf_in_fits is not None:
            return

        # Try to import stdatamodels for ASDF-in-FITS embedding
        if self._py311_or_higher:
            try:
                # Check version of stdatamodels
                from stdatamodels import __version__ as stdata_version
                from stdatamodels import asdf_in_fits

                if Version(stdata_version) < Version("4.1.0"):
                    warnings.warn(
                        "The `stdatamodels` package is not available in the correct version (>=4.1.0); "
                        "ASDF-in-FITS embedding will be skipped for these cutouts. Install the optional "
                        'dependency with: pip install "astrocut[all]" or pip install stdatamodels>=4.1.0',
                        ModuleWarning,
                    )
                else:
                    self._asdf_in_fits = asdf_in_fits
            except ImportError:
                warnings.warn(
                    "The `stdatamodels` package cannot be imported; ASDF-in-FITS embedding will be "
                    "skipped for these cutouts. Install the optional dependency with: "
                    'pip install "astrocut[all]" or pip install stdatamodels>=4.1.0',
                    ModuleWarning,
                )
        else:
            warnings.warn(
                "ASDF-in-FITS embedding requires Python 3.11 or higher. Skipping embedding for these cutouts.",
                ModuleWarning,
            )

    def get_image_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
        stretch: Optional[str] = "asinh",
        minmax_percent: Optional[List[float]] = None,
        minmax_value: Optional[List[float]] = None,
        invert: Optional[bool] = False,
        colorize: Optional[bool] = False,
        flip_orientation: Optional[bool] = True,
        stretch_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Table:
        """
        Get the cutouts as an `astropy.table.Table` with columns for input file, coordinate, and the corresponding
        `~PIL.Image` object representing the image cutout.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.
        stretch : str
            Optional, default 'asinh'. The stretch to apply to the image array.
            Valid values are: asinh, sinh, sqrt, log, linear
        minmax_percent : List[float]
            Optional. Interval based on a keeping a specified fraction of pixels (can be asymmetric)
            when scaling the image. The format is [lower percentile, upper percentile], where pixel
            values below the lower percentile and above the upper percentile are clipped.
            Only one of minmax_percent and minmax_value should be specified.
        minmax_value : List[float]
            Optional. Interval based on user-specified pixel values when scaling the image.
            The format is [min value, max value], where pixel values below the min value and above
            the max value are clipped.
            Only one of minmax_percent and minmax_value should be specified.
        invert : bool
            Optional, default False.  If True the image is inverted (light pixels become dark and vice versa).
        colorize : bool
            Optional, default False. If True, the first three cutouts will be combined into a single RGB image.
        flip_orientation : bool
            Optional, default True. If True, the cutout images are flipped vertically to match the orientation
            of the input images.
        stretch_kwargs : dict, optional
            Optional keyword arguments to pass to the stretch function.

        Returns
        -------
        image_cutouts : `astropy.table.Table`
            Table with columns for input file(s), coordinate, and the corresponding `~PIL.Image` object representing
            the image cutout.
        """
        image_iter = self.iter_image_cutouts(
            input_files=input_files,
            coordinates=coordinates,
            stretch=stretch,
            minmax_percent=minmax_percent,
            minmax_value=minmax_value,
            invert=invert,
            colorize=colorize,
            flip_orientation=flip_orientation,
            stretch_kwargs=stretch_kwargs,
        )
        return self._build_cutout_table(image_iter, object_cutout=True)

    def iter_image_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
        stretch: Optional[str] = "asinh",
        minmax_percent: Optional[List[float]] = None,
        minmax_value: Optional[List[float]] = None,
        invert: Optional[bool] = False,
        colorize: Optional[bool] = False,
        flip_orientation: Optional[bool] = True,
        stretch_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Tuple[str, SkyCoord, Image]]:
        """
        Yield image cutouts lazily for the selected file/coordinate pairs.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.
        stretch : str
            Optional, default 'asinh'. The stretch to apply to the image array.
            Valid values are: asinh, sinh, sqrt, log, linear
        minmax_percent : List[float]
            Optional. Interval based on a keeping a specified fraction of pixels (can be asymmetric)
            when scaling the image. The format is [lower percentile, upper percentile], where pixel
            values below the lower percentile and above the upper percentile are clipped.
            Only one of minmax_percent and minmax_value should be specified.
        minmax_value : List[float]
            Optional. Interval based on user-specified pixel values when scaling the image.
            The format is [min value, max value], where pixel values below the min value and above
            the max value are clipped.
            Only one of minmax_percent and minmax_value should be specified.
        invert : bool
            Optional, default False. If True the image is inverted (light pixels become dark and vice versa).
        colorize : bool
            Optional, default False. If True, the first three cutouts will be combined into a single RGB image.
        flip_orientation : bool
            Optional, default True. If True, the cutout images are flipped vertically to match the orientation
            of the input images.
        stretch_kwargs : dict, optional
            Optional keyword arguments to pass to the stretch function.

        Yields
        ------
        tuple
            Tuples of (input file(s), coordinate, `~PIL.Image`).
        """
        yield from self._iter_image_cutout_rows(
            input_files=input_files,
            coordinates=coordinates,
            stretch=stretch,
            minmax_percent=minmax_percent,
            minmax_value=minmax_value,
            invert=invert,
            colorize=colorize,
            flip_orientation=flip_orientation,
            stretch_kwargs=stretch_kwargs,
        )

    def _iter_selected_cutouts(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Iterator[Tuple[str, SkyCoord, Cutout2D]]:
        """
        Yield selected ASDF cutouts as (file, coordinate, cutout).
        """
        for file, coord in self.iter_file_coord_pairs(input_files=input_files, coordinates=coordinates):
            yield file, SkyCoord(coord, unit="deg"), self.cutouts_by_file[file][coord]

    def _warn_too_many_color_cutouts(self, coord: SkyCoord):
        """
        ASDF-specific warning when more than three cutouts exist for one coordinate.
        """
        warnings.warn(
            f"More than 3 cutouts found for coordinate {coord.to_string(precision=8)}. "
            "Only the first three will be used for the color cutout.",
            InputWarning,
        )

    def _handle_insufficient_color_cutouts(self, coord: SkyCoord) -> bool:
        """
        ASDF-specific policy for insufficient RGB inputs: warn and skip this coordinate.
        """
        warnings.warn(
            f"Color cutouts require 3 input images (RGB) for coordinate {coord}. "
            "If you supplied 3 images one of the cutouts may have been empty.",
            InputWarning,
        )
        return False

    def iter_file_coord_pairs(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Iterator[Tuple[str, str]]:
        """
        Yield tuples for each valid (input_file, coordinate) pair.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.

        Returns
        -------
        iterator
            Iterator of (input_file, coordinate) for valid pairs.
        """
        files_to_include, coords_to_include = self._resolve_selection(input_files, coordinates)
        for file in files_to_include:
            for coord in coords_to_include:
                if coord not in self.cutouts_by_file[file]:
                    continue  # Skip coordinates that are not associated with this file
                yield file, coord

    def _resolve_selection(
        self,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> Tuple[List[Union[str, Path, S3Path]], List[SkyCoord]]:
        """
        Resolve the input files and coordinates to include in the cutout results.

        Parameters
        ----------
        input_files : list, optional
            List of input files to include. If None, all files in the cutout results are included.
        coordinates : list, optional
            List of coordinates to include. If None, all coordinates in the cutout results are included.

        Returns
        -------
        files_to_include : list
            List of input files to include in the cutout results.
        coords_to_include : list
            List of string coordinates to include in the cutout results.
        """
        # Determine which files to include
        if input_files is None:
            files_to_include = list(self.cutouts_by_file.keys())
        else:
            files_to_include = input_files if isinstance(input_files, (list, tuple)) else [input_files]
            files_to_include = [str(file) for file in files_to_include]

            for file in files_to_include:
                if file not in self.cutouts_by_file:
                    raise InvalidInputError(f"Input file {file} is not in the cutout results.")

        # Determine which coordinates to include
        all_coords = []
        for file in files_to_include:
            all_coords.extend(self.cutouts_by_file[file].keys())
        # Remove duplicates while preserving order
        all_coords = list(dict.fromkeys(all_coords))

        if coordinates is None:
            coords_to_include = all_coords
        else:
            coords_to_include = self._normalize_coordinates_input(coordinates)
            for i, coord in enumerate(coords_to_include):
                if isinstance(coord, SkyCoord):
                    coords_to_include[i] = coord.to_string(precision=8)
                elif isinstance(coord, str):
                    try:
                        coords_to_include[i] = SkyCoord(coord, unit="deg").to_string(precision=8)
                    except Exception as e:
                        raise InvalidInputError(f"Invalid coordinate string: {coord}. Error: {e}")
                else:
                    raise InvalidInputError(f"Coordinate {coord} is not a valid SkyCoord or string.")

            for coord in coords_to_include:
                if coord not in all_coords:
                    raise InvalidInputError(f"Input coordinate {coord} is not in the cutout results.")

        return files_to_include, coords_to_include

    def _concurrent_reads(self, files: list) -> int:
        """
        Return how many input files to read at once: 1 unless reading them concurrently pays.

        Reading a cloud-hosted file is mostly waiting on the network, so lite cutouts of
        two or more cloud files are read concurrently. Full cutouts are not, since each
        file then loads every full-size array into memory. Neither are local files,
        whose reading is mostly Python work that threads cannot overlap.
        """
        if not self._lite:
            return 1
        n_cloud = sum(1 for file in files if _is_cloud_file(file))
        return min(n_cloud, _MAX_CONCURRENT_CLOUD_FILES) if n_cloud > 1 else 1

    def cutout(self) -> Union[str, List[str], List[fits.HDUList]]:
        """
        Generate cutouts from a list of input images.

        Returns
        -------
        cutout_path : Path | list
            Cutouts as memory objects or path(s) to the written cutout files.

        Raises
        ------
        InvalidQueryError
            If no cutouts overlap image data, or all cutouts are empty and ``allow_empty=False``.
        """
        # Track start time
        start_time = monotonic()

        # Cutout each input file
        files = list(self._input_files)
        workers = self._concurrent_reads(files)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # The worker threads must see the same asdf configuration as the caller,
                # and asdf keeps it per thread. If the caller has changed it in an
                # `asdf.config_context`, read the files one at a time instead.
                caller_config = asdf.get_config()
                if pool.submit(asdf.get_config).result() is caller_config:
                    # Each read runs in a copy of the caller's context variables (numpy's
                    # error state, for one). Outcomes are stored, and warnings issued, in
                    # input order, exactly as when reading one file at a time.
                    contexts = [contextvars.copy_context() for _ in files]
                    outcomes = pool.map(lambda context, file: context.run(self._read_cutouts, file), contexts, files)
                    for file, outcome in zip(files, outcomes):
                        self._store_cutouts(file, outcome)
                else:
                    workers = 1
        if workers == 1:
            for file in files:
                self._cutout_file(file)

        # If no cutouts contain data, raise exception
        if not self.cutouts_by_file:
            raise InvalidQueryError("Cutout contains no data! (Check image footprint.)")

        # Log total time elapsed
        log.debug("Total time: %.2f sec", monotonic() - start_time)

        return self.cutouts

    def _get_cloud_file(self, input_file: Union[str, S3Path]):
        """
        Open a cloud-hosted file using fsspec.

        Parameters
        ----------
        input_file : str | S3Path
            The input file S3 URI or HTTP(S) URL.

        Returns
        -------
        file-like object
            An open binary file handle for the cloud resource.
        """
        # Import fsspec here to avoid adding it as a dependency for users who don't need cloud support
        import fsspec

        if _is_http_url(input_file):
            return self._get_http_file(input_file)

        fsspec_kwargs = {}
        if self._key is None and self._secret is None and self._token is None:
            fsspec_kwargs["anon"] = True
        else:
            if self._key is not None:
                fsspec_kwargs["key"] = self._key
            if self._secret is not None:
                fsspec_kwargs["secret"] = self._secret
            if self._token is not None:
                fsspec_kwargs["token"] = self._token
        fsspec_kwargs.update(self._storage_options)

        # Shrink fsspec's read-ahead from 5 MB to 1 MB. Reading a cutout means many small
        # reads: the ASDF tree and block index, then the chunk headers of a compressed
        # block. Against 5 MB blocks each of those drags in megabytes that are thrown away.
        # The cache also keeps both ends of the file (see `_cloud_cache_type`).
        try:
            return fsspec.open(
                input_file,
                mode="rb",
                default_cache_type=_cloud_cache_type(),
                default_block_size=1 << 20,
                **fsspec_kwargs,
            )
        except TypeError:  # a backend that does not accept these options
            return fsspec.open(input_file, mode="rb", **fsspec_kwargs)

    def _get_http_file(self, url: str):
        """
        Open a file served over HTTP(S) with fsspec's HTTP filesystem.

        The server must support ranged GET requests for a cutout to read only part of the
        file. Options such as authorization headers come from ``storage_options``. Requests
        that the server rate-limits (HTTP 429) or briefly refuses (502 to 504) are retried.
        The file is opened through the filesystem rather than with `fsspec.open`, which
        would treat the ``?`` of a query string as a glob character and pass open options
        to the filesystem instead.
        """
        import fsspec

        protocol = url.split("://", 1)[0].lower()
        options = {"get_client": _http_get_client, **self._storage_options}
        filesystem = fsspec.filesystem(protocol, **options)
        return filesystem.open(
            url,
            mode="rb",
            block_size=1 << 20,
            cache_type=_cloud_cache_type(),
            size=_http_size(filesystem, url),
        )

    def _convert_gwcs_to_fits_wcs(self, gwcsobj: gwcs.wcs.WCS) -> WCS:
        """
        Convert a GWCS object to an approximated FITS WCS object.

        Parameters
        ----------
        gwcsobj : gwcs.wcs.WCS
            The GWCS object to convert.

        Returns
        -------
        wcs_updated : `~astropy.wcs.WCS`
            The approximated FITS WCS object.
        """
        if gwcsobj in self._gwcs_to_fits_cache:
            return self._gwcs_to_fits_cache[gwcsobj]

        # Convert the gwcs object to an astropy FITS WCS header
        header = gwcsobj.to_fits_sip()

        # Update WCS header with some keywords that it's missing.
        # Otherwise, it won't work with astropy.wcs tools (TODO: Figure out why. What are these keywords for?)
        for k in ["cpdis1", "cpdis2", "det2im1", "det2im2", "sip"]:
            if k not in header:
                header[k] = "na"

        # New WCS object with updated header
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs_updated = WCS(header)

        self._gwcs_to_fits_cache[gwcsobj] = wcs_updated
        return wcs_updated

    def _fits_wcs_for_cutouts(
        self, gwcsobj: gwcs.wcs.WCS, pixel_positions: List[Tuple[float, float]]
    ) -> List[Optional[WCS]]:
        """
        Build the FITS WCS of each cutout from the GWCS at the cutout.

        For each cutout, the GWCS is evaluated at the cutout center and one pixel to each
        side, and these five points give a TAN projection with a CD matrix and no SIP
        terms. That WCS is kept if it agrees with the GWCS to within
        `LINEAR_WCS_TOLERANCE_PIXELS` at the four corners of the cutout. Otherwise SIP
        polynomials are fitted to the GWCS over the cutout and a margin around it, or over
        the whole detector when the cutout is nearly as large as the detector.

        The GWCS costs about the same to evaluate at one point as at many, so the points of
        all the cutouts go through it together: in one call when the cutout size is in
        pixels, and in two when it is an angle, which needs the pixel scale first.

        Parameters
        ----------
        gwcsobj : gwcs.wcs.WCS
            The GWCS of the input file.
        pixel_positions : list
            The (x, y) pixel position of each cutout center. Positions that are not finite
            get None.

        Returns
        -------
        wcs_list : list
            A `~astropy.wcs.WCS` for each position, or None.
        """
        wcs_list: List[Optional[WCS]] = [None] * len(pixel_positions)
        valid = [i for i, position in enumerate(pixel_positions) if np.all(np.isfinite(position))]
        if not valid:
            return wcs_list

        def evaluate(point_sets):
            """Evaluate the GWCS at several sets of pixels in one call, and split the result."""
            sky = _evaluate_gwcs(
                gwcsobj, np.concatenate([x for x, _ in point_sets]), np.concatenate([y for _, y in point_sets])
            )
            if sky is None:
                return [None] * len(point_sets)
            out, start = [], 0
            for x, _ in point_sets:
                out.append((sky[0][start : start + len(x)], sky[1][start : start + len(x)]))
                start += len(x)
            return out

        extent = _cutout_extent_pixels(None, self._cutout_size)  # None for an angular size
        stencils = [_linearization_stencil(pixel_positions[i]) for i in valid]
        if extent is not None:
            corners = [_cutout_corners(pixel_positions[i], extent) for i in valid]
            sky = evaluate(stencils + corners)
            stencil_sky, corner_sky = sky[: len(valid)], sky[len(valid) :]
            local = [_local_linear_wcs(gwcsobj, pixel_positions[i], s) for i, s in zip(valid, stencil_sky)]
            extents = [extent] * len(valid)
        else:
            stencil_sky = evaluate(stencils)
            local = [_local_linear_wcs(gwcsobj, pixel_positions[i], s) for i, s in zip(valid, stencil_sky)]
            extents = [_cutout_extent_pixels(w, self._cutout_size) for w in local]
            measurable = [j for j, (w, e) in enumerate(zip(local, extents)) if w is not None and e is not None]
            corner_sky = [None] * len(valid)
            if measurable:
                sky = evaluate([_cutout_corners(pixel_positions[valid[j]], extents[j]) for j in measurable])
                for j, corner in zip(measurable, sky):
                    corner_sky[j] = corner

        for j, i in enumerate(valid):
            wcs_local, cutout_extent = local[j], extents[j]
            if wcs_local is not None and cutout_extent is not None and corner_sky[j] is not None:
                error = _linear_wcs_error_pixels(gwcsobj, wcs_local, pixel_positions[i], cutout_extent, corner_sky[j])
                if error is not None and error <= LINEAR_WCS_TOLERANCE_PIXELS:
                    wcs_list[i] = wcs_local
                    continue
            wcs_list[i] = self._fitted_fits_wcs(gwcsobj, pixel_positions[i], cutout_extent)
        return wcs_list

    def _fitted_fits_wcs(self, gwcsobj: gwcs.wcs.WCS, pixel_position: Tuple[float, float], extent) -> WCS:
        """
        Fit SIP polynomials to the GWCS over a cutout and a margin around it.

        Fitting over the cutout, rather than over the whole detector, is faster and more
        accurate where the cutout is. When the cutout is nearly as large as the detector,
        or its size in pixels is unknown, the whole detector is fitted, once per file.
        """
        bounding_box = _local_bounding_box(gwcsobj, pixel_position, extent)
        if bounding_box is None:
            return self._convert_gwcs_to_fits_wcs(gwcsobj)

        header = gwcsobj.to_fits_sip(bounding_box=bounding_box)
        for k in ["cpdis1", "cpdis2", "det2im1", "det2im2", "sip"]:
            if k not in header:
                header[k] = "na"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WCS(header)

    def _get_fill_value(self, dtype: np.dtype) -> Union[int, float]:
        """
        Get the appropriate fill value for a given data type, converting if necessary.

        Parameters
        ----------
        dtype : np.dtype
            The data type of the input array.

        Returns
        -------
        fill_value : int | float
            The fill value converted to the appropriate type if necessary.
        """
        if dtype in self._fill_value_cache:
            return self._fill_value_cache[dtype]

        fill_value = self._fill_value
        if np.issubdtype(dtype, np.integer) and not isinstance(fill_value, int):
            log.debug("Input data array has integer data type, converting fill_value to integer.")
            try:
                fill_value = int(self._fill_value)
            except ValueError:
                fill_value = 0  # Default to 0 if conversion fails

        self._fill_value_cache[dtype] = fill_value
        return fill_value

    def _stage_cutout_rows(self, array, placements: List[Tuple[Tuple[float, float], WCS]]):
        """
        Return a stand-in for ``array`` that holds only the rows the cutouts need.

        A Roman science array is stored as one lz4-compressed block, so reading it the
        ordinary way decompresses the whole detector to make a small cutout. Instead,
        probe each cutout's geometry against an uninitialized array of the same shape
        and dtype, which costs nothing because untouched pages are never given memory,
        and then decompress only the rows the cutouts read. Each compressed chunk is
        decompressed once, however many cutouts need it. `~astropy.nddata.Cutout2D`
        reads nothing outside those rows, so the cutouts are identical to cutouts of
        the fully loaded array.

        Returns ``array`` unchanged whenever the partial read does not apply, e.g. for
        an uncompressed block, an array already in memory, or a plain `~numpy.ndarray`.

        Parameters
        ----------
        array : `~numpy.ndarray` | `~asdf.tags.core.ndarray.NDArrayType`
            The input data array.
        placements : list
            The ``(position, wcs)`` of each cutout to be made from ``array``, where
            ``position`` is the (x, y) pixel position of the cutout center.

        Returns
        -------
        source : `~numpy.ndarray` | `~asdf.tags.core.ndarray.NDArrayType`
            Either ``array`` itself, or an array of the same shape whose cutout rows
            have been filled in from the file.
        """
        if not isinstance(array, NDArrayType) or not placements:
            return array
        try:
            shape = tuple(int(dim) for dim in array.shape)
            dtype = np.dtype(array.dtype)
        except Exception:  # noqa: BLE001 - an unusual array just takes the slow path
            return array
        if len(shape) != 2:
            return array

        staging = np.empty(shape, dtype=dtype)
        fill_value = self._get_fill_value(dtype)
        size = (self._cutout_size[1], self._cutout_size[0])
        bands = []
        for position, wcs in placements:
            try:
                probe = Cutout2D(
                    staging, position=position, wcs=wcs, size=size, mode="partial", fill_value=fill_value, copy=False
                )
            except NoOverlapError:
                continue  # reported when the cutout itself is made
            rows = probe.slices_original[0]
            bands.append((rows.start, rows.stop))

        if not bands or read_row_bands(array, bands, staging) is None:
            return array
        log.debug("Read %d row band(s) of a %s array instead of the full array", len(bands), shape)
        return staging

    def _make_cutout(self, array: np.ndarray, position: tuple, wcs: WCS) -> Cutout2D:
        """
        Helper to generate a Cutout2D and return plain ndarray data.

        Parameters
        ----------
        array : np.ndarray
            The input data array.
        position : tuple
            The (x, y) position of the cutout center.
        wcs : WCS
            The WCS object associated with the input array.

        Returns
        -------
        cutout : Cutout2D
            The generated cutout.
        """
        # If the array has an integer data type, fill_value must be an integer
        fill_value = self._get_fill_value(array.dtype)

        cutout = Cutout2D(
            array,
            position=position,
            wcs=wcs,
            size=(self._cutout_size[1], self._cutout_size[0]),
            mode="partial",
            fill_value=fill_value,
            # Keep cutouts detached from source arrays so downstream serialization
            # does not preserve references to full-size parent data.
            copy=True,
        )

        # Strip units if present
        if isinstance(cutout.data, Quantity):
            cutout.data = cutout.data.value

        return cutout

    def _apply_cutout_slices(self, array: np.ndarray, data_cutout: Cutout2D) -> np.ndarray:
        """
        Apply an existing Cutout2D footprint to another aligned array.

        Parameters
        ----------
        array : np.ndarray
            The input array to apply the cutout slices to.
        data_cutout : Cutout2D
            The Cutout2D object containing the original cutout slices.

        Returns
        -------
        result : np.ndarray
            The cutout array with the same shape as the input array, where the cutout region is filled
            with data from the input array and the rest is filled with the fill value.
        """
        orig_slices = data_cutout.slices_original
        cutout_slices = data_cutout.slices_cutout
        out_shape = data_cutout.data.shape
        fill_value = self._get_fill_value(array.dtype)

        # Build a result array for the cutout filled with the fill value
        result = np.empty(array.shape[:-2] + out_shape, dtype=array.dtype)

        # Insert original data into the cutout region of the result array
        result[..., cutout_slices[0], cutout_slices[1]] = array[..., orig_slices[0], orig_slices[1]]

        # Fill the rest of the result array with the fill value
        result[..., : cutout_slices[0].start, :] = fill_value
        result[..., cutout_slices[0].stop :, :] = fill_value
        result[..., :, : cutout_slices[1].start] = fill_value
        result[..., :, cutout_slices[1].stop :] = fill_value

        return result

    def _get_cutout_data(self, mission_tree: dict, wcs: WCS, pixel_coords: Tuple[int, int]) -> Cutout2D:
        """
        Get the cutout data from the input image.

        Parameters
        ----------
        mission_tree : dict
            The mission-specific tree of the input file.
        wcs : `~astropy.wcs.WCS`
            The approximated WCS of the input image.
        pixel_coords : tuple
            The pixel coordinates closest to the center of the cutout.

        Returns
        -------
        img_cutout : `~astropy.nddata.Cutout2D`
            The cutout object.
        """
        # Shape of data array
        mission_data = mission_tree["data"]
        data_shape = mission_data.shape

        # Make data cutout
        data_cutout = self._make_cutout(mission_data, pixel_coords, wcs)

        # If full cutout, apply the same cutout slices to other arrays in the mission tree that
        # are aligned with the data array, i.e. have the same shape in the last two dimensions
        if not self._lite:
            for key, obj in mission_tree.items():
                if not isinstance(obj, (np.ndarray, NDArrayType)):
                    continue  # Skip non-array objects

                shape = obj.shape
                if shape[-2:] != data_shape[-2:]:
                    continue  # Skip arrays not aligned with science data

                log.debug("Original %s shape: %s", key, shape)

                arr_cutout = self._apply_cutout_slices(obj, data_cutout)
                mission_tree[key] = arr_cutout

                log.debug("%s cutout shape: %s", key, arr_cutout.shape)

        return data_cutout

    def _slice_gwcs(self, cutout: Cutout2D, gwcs: gwcs.wcs.WCS) -> gwcs.wcs.WCS:
        """
        Slice the original gwcs object.

        "Slices" the original gwcs object down to the cutout shape.  This is a hack
        until proper gwcs slicing is in place a la fits WCS slicing.  The ``slices``
        keyword input is a tuple with the x, y cutout boundaries in the original image
        array, e.g. ``cutout.slices_original``.  Astropy Cutout2D slices are in the form
        ((ymin, ymax, None), (xmin, xmax, None))

        Parameters
        ----------
        cutout : astropy.nddata.Cutout2D
            The cutout object.
        gwcs : gwcs.wcs.WCS
            The original GWCS from the input image.

        Returns
        -------
        gwcs.wcs.WCS
            The sliced GWCS object.
        """
        # Copy the original gwcs object, so that slicing it does not change the input's GWCS
        tmp = _copy_gwcs_for_slicing(gwcs)

        # Get the cutout array bounds and create a new shift transform to the cutout
        # Add the new transform to the gwcs
        slices = cutout.slices_original
        xmin, xmax = slices[1].start, slices[1].stop
        ymin, ymax = slices[0].start, slices[0].stop
        shape = (xmax - xmin, ymax - ymin)
        offsets = models.Shift(xmin, name="cutout_offset1") & models.Shift(ymin, name="cutout_offset2")
        tmp.insert_transform("detector", offsets, after=True)

        # Modify the gwcs bounding box to the cutout shape
        tmp.bounding_box = ((0, shape[0] - 1), (0, shape[1] - 1))
        tmp.pixel_shape = shape
        tmp.array_shape = shape[::-1]
        return tmp

    @staticmethod
    def _update_wcsinfo(meta: dict, cutout_wcs: gwcs.wcs.WCS) -> None:
        """
        Update spatial metadata that depends on the cutout array extent.

        Parameters
        ----------
        meta : dict
            The metadata dictionary containing the 'wcsinfo' section.
        cutout_wcs : gwcs.wcs.WCS
            The WCS object of the cutout.
        """
        if "wcsinfo" not in meta:
            return

        wcsinfo = deepcopy(meta["wcsinfo"])
        footprint = np.asarray(cutout_wcs.footprint(axis_type="spatial"))
        coordinates = " ".join(f"{value:.9f}" for value in footprint.ravel())
        wcsinfo["s_region"] = f"POLYGON ICRS {coordinates}"

        # Check if the required L3 fields are present in the wcsinfo before updating them
        l3_fields = {"x_ref", "y_ref", "image_shape", "pixel_scale", "orientation"}
        if l3_fields.issubset(wcsinfo):

            def as_float(value):
                # Convert the value to a float, handling Quantity objects
                return float(value.value) if isinstance(value, Quantity) else float(value)

            pixel_shape = tuple(cutout_wcs.pixel_shape)
            center_pixel = tuple((size - 1) / 2 for size in pixel_shape)
            center_world = cutout_wcs(*center_pixel)

            reference_pixel = cutout_wcs.invert(wcsinfo["ra_ref"], wcsinfo["dec_ref"], with_bounding_box=False)
            wcsinfo["x_ref"] = as_float(reference_pixel[0])
            wcsinfo["y_ref"] = as_float(reference_pixel[1])

            center_coord = SkyCoord(*center_world, unit="deg")
            x_world = cutout_wcs(center_pixel[0] + 1, center_pixel[1], with_bounding_box=False)
            y_world = cutout_wcs(center_pixel[0], center_pixel[1] + 1, with_bounding_box=False)
            x_scale = center_coord.separation(SkyCoord(*x_world, unit="deg")).degree
            y_scale = center_coord.separation(SkyCoord(*y_world, unit="deg")).degree
            local_scale = float(np.sqrt(x_scale * y_scale))

            orientation_pixel = (center_pixel[0], center_pixel[1] + 100)
            orientation_world = cutout_wcs(*orientation_pixel, with_bounding_box=False)
            local_orientation = center_coord.position_angle(SkyCoord(*orientation_world, unit="deg")).degree

            wcsinfo["image_shape"] = list(cutout_wcs.array_shape)
            wcsinfo["ra"] = as_float(center_world[0])
            wcsinfo["dec"] = as_float(center_world[1])
            wcsinfo["pixel_scale"] = local_scale
            wcsinfo["orientation"] = local_orientation

        meta["wcsinfo"] = wcsinfo

    def _output_validation_context(self, validate_output: Optional[bool] = None):
        """
        Return a context manager that turns off asdf write validation unless it is wanted.

        ``validate_output`` defaults to the class attribute of the same name.
        """
        if validate_output is None:
            validate_output = self.validate_output
        return nullcontext() if validate_output else skip_asdf_write_validation()

    def _open_asdf(self, file_handle):
        """
        Open an input ASDF file, skipping schema validation of its tree.

        A cutout reads a handful of nodes out of a file the archive produced. Validating
        the whole tree against its schemas on every open is the largest cost of opening a
        Roman exposure, and it says nothing about whether a cutout can be made. asdf 6
        skips this validation by default, and asdf 4 and 5 do not. Set the class attribute
        ``validate_on_read`` to True to validate with any version of asdf.

        Parameters
        ----------
        file_handle : str | Path | file-like object
            The input file, or an open binary file handle for it.

        Returns
        -------
        af : `~asdf.AsdfFile`
            The open ASDF file.
        """
        # `asdf.config_context` works on a shallow copy of the active configuration. If
        # that configuration has not loaded asdf's extensions yet, the copy loads them
        # itself and throws them away on exit, so the first write loads them again and a
        # process that only reads loads them on every open. Load them on the active
        # configuration first, so the copy shares them.
        asdf.get_config().extensions
        with asdf.config_context() as config:
            config.validate_on_read = bool(self.validate_on_read)
            return asdf.open(file_handle, **self._asdf_open_kwargs)

    def _cutout_file(self, file: Union[str, Path, S3Path]):
        """
        Create the cutouts from a single input file.

        Parameters
        ----------
        file : str | Path | S3Path
            The input file to create cutouts from.
        """
        self._store_cutouts(file, self._read_cutouts(file))

    def _store_cutouts(self, file: Union[str, Path, S3Path], outcome: list):
        """
        Record the outcome of `_read_cutouts` for one input file.

        Stores each cutout and its ASDF tree, and issues each warning, in the order in
        which `_read_cutouts` produced them.
        """
        input_file = _input_name(file)
        for event in outcome:
            if event[0] == "warning":
                warnings.warn(event[1], DataWarning)
            else:
                _, coord_key, data_cutout, tree = event
                self.cutouts_by_file.setdefault(input_file, {})[coord_key] = data_cutout
                self._asdf_trees.setdefault(input_file, {})[coord_key] = tree

    def _read_cutouts(self, file: Union[str, Path, S3Path]) -> list:
        """
        Make the cutouts from a single input file without recording them.

        Apart from its caches, nothing on ``self`` is changed, so different files can be
        read at the same time. `_store_cutouts` then records the outcomes in input order.

        Parameters
        ----------
        file : str | Path | S3Path
            The input file to create cutouts from.

        Returns
        -------
        outcome : list
            In order, ``("warning", message)`` for each warning to issue, and
            ``("cutout", coordinate key, Cutout2D, ASDF tree)`` for each cutout.
        """
        outcome = []
        input_file = _redact_url(_input_name(file))  # the name used in messages and written records
        cloud_file = None
        # If file comes from AWS cloud bucket, open it with fsspec and pass the file handle to ASDF.
        if _is_cloud_file(file):
            cloud_file = self._get_cloud_file(file)

        if cloud_file is not None:
            asdf_file = cloud_file
        else:
            asdf_file = nullcontext(file)

        with asdf_file as file_handle:
            with self._open_asdf(file_handle) as af:
                # Load the data from the input file
                tree = af.tree
                mission_tree = tree[self._mission_kwd] if self._mission_kwd in tree else None
                if mission_tree is None:
                    outcome.append(
                        (
                            "warning",
                            f"File {input_file} does not contain the expected mission keyword "
                            f"'{self._mission_kwd}'. Skipping...",
                        )
                    )
                    return outcome

                # Skip if the file does not contain a GWCS object
                gwcs = mission_tree["meta"].get("wcs", None)
                if gwcs is None:
                    outcome.append(("warning", f"File {input_file} does not contain a GWCS object. Skipping..."))
                    return outcome

                new_mission_tree = {"meta": mission_tree.get("meta", {})}

                data_shape = mission_tree["data"].shape

                for key, value in mission_tree.items():
                    if isinstance(value, (np.ndarray, NDArrayType)):
                        if value.shape[-2:] == data_shape[-2:]:
                            new_mission_tree[key] = value

                # Find where each requested coordinate falls on the image, and build the FITS WCS
                # of each cutout from the GWCS there
                pixel_positions = _center_pixels(
                    gwcs, [coord.ra.deg for coord in self._coordinates], [coord.dec.deg for coord in self._coordinates]
                )
                wcs_list = self._fits_wcs_for_cutouts(gwcs, pixel_positions)

                # Read only the rows of the science array that the cutouts need
                placements = [(position, wcs) for position, wcs in zip(pixel_positions, wcs_list) if wcs is not None]
                try:
                    new_mission_tree["data"] = self._stage_cutout_rows(new_mission_tree["data"], placements)
                except RemoteReadError as exc:
                    # Rather than download the whole compressed array after a network error
                    outcome.append(("warning", f"Could not read the cutout rows of {input_file} ({exc}), skipping..."))
                    return outcome

                # For each requested coordinate, attempt to make a cutout if it overlaps
                for coord, pixel_coords, wcs in zip(self._coordinates, pixel_positions, wcs_list):
                    if any(np.isnan(pixel_coords)):
                        outcome.append(
                            (
                                "warning",
                                f"Coordinate {coord} is outside the footprint of file {input_file}. "
                                "Skipping this coordinate for this file.",
                            )
                        )
                        continue

                    # Make a per-coordinate copy because _get_cutout_data may modify the mission_tree
                    # in place if not in lite mode
                    coord_mission_tree = dict(new_mission_tree)
                    coord_mission_tree["meta"] = dict(new_mission_tree["meta"])

                    try:
                        data_cutout = self._get_cutout_data(coord_mission_tree, wcs, pixel_coords)
                    except NoOverlapError:
                        # Skip coordinates that do not overlap this file
                        outcome.append(
                            (
                                "warning",
                                f"Cutout of {input_file} at {coord} does not overlap the image. "
                                "Skipping this coordinate for this file.",
                            )
                        )
                        continue

                    data = data_cutout.data
                    is_empty = not np.any(np.nan_to_num(data, nan=0.0))
                    if is_empty and not self._allow_empty:
                        # No useful data for this coordinate in this file
                        outcome.append(("warning", f"Cutout of {input_file} at {coord} contains no data, skipping..."))
                        continue

                    coord_key = coord.to_string(precision=8)
                    sliced_gwcs = self._slice_gwcs(data_cutout, gwcs)

                    if self._lite:
                        lite_meta = {"wcs": sliced_gwcs, "orig_file": input_file, "coordinate": coord_key}
                        if is_empty:
                            lite_meta["empty"] = True
                        tree = {self._mission_kwd: {"meta": lite_meta, "data": data}}
                    else:
                        coord_mission_tree["meta"]["wcs"] = sliced_gwcs
                        self._update_wcsinfo(coord_mission_tree["meta"], sliced_gwcs)
                        coord_mission_tree["meta"]["orig_file"] = input_file
                        coord_mission_tree["meta"]["coordinate"] = coord_key
                        if is_empty:
                            coord_mission_tree["meta"]["empty"] = True
                        tree = {self._mission_kwd: coord_mission_tree}

                    # Store the Cutout2D object and associated metadata
                    outcome.append(("cutout", coord_key, data_cutout, tree))
        return outcome

    def _make_cutout_filename(self, file: str, output_format: str, coord: str) -> str:
        """
        Generate a standardized filename for the cutout.

        Overrides the superclass method to include the '_lite' tag if applicable and the output format.

        Parameters
        ----------
        file : str
            The input file name.
        output_format : str
            The output format to write the cutout to. Options are '.fits' and '.asdf'.
        coord : str
            The coordinate string associated with the cutout.

        Returns
        -------
        filename : str
            The generated filename for the cutout.
        """
        ra, dec = coord.split()

        return "{}_{:.7f}_{:.7f}_{}-x-{}{}_astrocut{}".format(
            _input_stem(file),
            float(ra),
            float(dec),
            str(self._cutout_size[0]).replace(" ", ""),
            str(self._cutout_size[1]).replace(" ", ""),
            "_lite" if self._lite else "",
            output_format,
        )

    def write_as_fits(
        self,
        output_dir: Union[str, Path] = ".",
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> List[str]:
        """
        Write the cutouts to disk or memory in FITS format.

        Parameters
        ----------
        output_dir : str | Path
            The output directory to write the cutouts to. Defaults to the current directory.

        Returns
        -------
        list
            A list of paths to the cutout FITS files.
        """
        return self._write_as_format(
            output_format=".fits", output_dir=output_dir, input_files=input_files, coordinates=coordinates
        )

    def write_as_asdf(
        self,
        output_dir: Union[str, Path] = ".",
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
        validate_output: Optional[bool] = None,
    ) -> List[str]:
        """
        Write the cutouts to disk or memory in ASDF format.

        Parameters
        ----------
        output_dir : str | Path
            The output directory to write the cutouts to. Defaults to the current directory.
        validate_output : bool
            Whether to validate the output ASDF files against their schemas. Defaults to the
            class attribute ``validate_output``, which is False. A cutout is built from parts
            of an input file that was already valid, and validating it costs more than
            making it.

        Returns
        -------
        list
            A list of paths to the cutout ASDF files.
        """
        return self._write_as_format(
            output_format=".asdf",
            output_dir=output_dir,
            input_files=input_files,
            coordinates=coordinates,
            validate_output=validate_output,
        )

    def _write_as_format(
        self,
        output_format: str,
        output_dir: Union[str, Path] = ".",
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
        validate_output: Optional[bool] = None,
    ) -> List[str]:
        """
        Write the cutout to disk in the specified output format.

        Parameters
        ----------
        output_format : str
            The output format to write the cutout to. Options are '.fits' and '.asdf'.
        output_dir : str | Path
            The output directory to write the cutouts to
        validate_output : bool, optional
            Whether to validate ASDF output against its schemas. Defaults to the class
            attribute ``validate_output``.

        Returns
        -------
        cutout_paths : list
            The path(s) to the cutout file(s) or the cutout memory objects.
        """
        if output_format == ".asdf":
            iterator = self.iter_asdf_cutouts(input_files=input_files, coordinates=coordinates)
        elif output_format == ".fits":
            iterator = self.iter_fits_cutouts(input_files=input_files, coordinates=coordinates)
        else:
            raise InvalidInputError(
                f'Output format {output_format} is not recognized. Valid options are ".asdf" and ".fits".'
            )

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        cutout_paths = []  # List to store paths to cutout files

        for file, coord_obj, cutout_obj in iterator:
            coord = coord_obj.to_string(precision=8)
            filename = self._make_cutout_filename(file, output_format, coord=coord)
            cutout_path = Path(output_dir, filename)

            if output_format == ".fits":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cutout_obj.writeto(cutout_path, overwrite=True, checksum=True)
            elif output_format == ".asdf":
                with self._output_validation_context(validate_output):
                    cutout_obj.write_to(cutout_path)

            cutout_paths.append(cutout_path.as_posix())

        log.debug("Cutout filepaths: %s", cutout_paths)
        return cutout_paths

    def write_as_img(
        self,
        *,
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
        stretch: Optional[str] = "asinh",
        minmax_percent: Optional[List[float]] = None,
        minmax_value: Optional[List[float]] = None,
        invert: Optional[bool] = False,
        colorize: Optional[bool] = False,
        output_format: str = ".jpg",
        output_dir: Union[str, Path] = ".",
        cutout_prefix: str = "cutout",
        flip_orientation: Optional[bool] = True,
        stretch_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Union[str, List[str]]:
        """
        Write the cutout to memory or to a file in an image format. If colorize is set, the first 3 cutouts
        will be combined into a single RGB image. Otherwise, each cutout will be written to a separate file.

        Parameters
        ----------
        input_files : list
            Optional. List of input image files to include in the output. If not specified, all input files will be
            included.
        coordinates : list
            Optional. List of coordinates to include in the output. If not specified, all coordinates will be included.
        stretch : str
            Optional, default 'asinh'. The stretch to apply to the image array.
            Valid values are: asinh, sinh, sqrt, log, linear
        minmax_percent : List[float]
            Optional. Interval based on a keeping a specified fraction of pixels (can be asymmetric)
            when scaling the image. The format is [lower percentile, upper percentile], where pixel
            values below the lower percentile and above the upper percentile are clipped.
            Only one of minmax_percent and minmax_value shoul be specified.
        minmax_value : List[float]
            Optional. Interval based on user-specified pixel values when scaling the image.
            The format is [min value, max value], where pixel values below the min value and above
            the max value are clipped.
            Only one of minmax_percent and minmax_value should be specified.
        invert : bool
            Optional, default False.  If True the image is inverted (light pixels become dark and vice versa).
        colorize : bool
            Optional, default False. If True, the first three cutouts will be combined into a single RGB image.
        flip_orientation : bool
            Optional, default True. If True, the cutout images are flipped vertically to match the
            orientation of the input images.
        output_format : str
            Optional, default '.jpg'. The output format for the cutout image(s).
        output_dir : str | `~pathlib.Path`
            Optional, default '.'. The directory to write the cutout image(s) to.
        cutout_prefix : str
            Optional, default 'cutout'. The prefix to add to the cutout image file name.
        stretch_kwargs : dict, optional
            Optional keyword arguments to pass to the stretch function.

        Returns
        -------
        cutout_path : List[Path]
            Path(s) to the written cutout files.

        Raises
        ------
        InvalidInputError
            If less than three inputs were provided for a colorized cutout.
        """
        # Parse the output format
        output_format = self._parse_output_format(output_format)

        image_cutouts = self.iter_image_cutouts(
            input_files=input_files,
            coordinates=coordinates,
            stretch=stretch,
            minmax_percent=minmax_percent,
            minmax_value=minmax_value,
            invert=invert,
            colorize=colorize,
            flip_orientation=flip_orientation,
            stretch_kwargs=stretch_kwargs,
        )

        # Create the output directory if it does not exist
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        cutout_paths = []  # List to store paths to cutout files

        # Set up output files and write them
        if colorize:  # Combine first three cutouts into a single RGB image
            for _, coord, img in image_cutouts:
                # Write the colorized cutout to disk
                filename = "{}_{:.7f}_{:.7f}_{}-x-{}_astrocut{}".format(
                    cutout_prefix,
                    coord.ra.deg,
                    coord.dec.deg,
                    str(self._cutout_size[0]).replace(" ", ""),
                    str(self._cutout_size[1]).replace(" ", ""),
                    output_format,
                )

                # Attempt to write image to file
                cutout_path = Path(output_dir, filename).as_posix()
                success = self._save_img_to_file(img, cutout_path)
                if success:
                    cutout_paths.append(cutout_path)

        else:  # Write each cutout to a separate image file
            for file, coord, img in image_cutouts:
                filename = "{}_{:.7f}_{:.7f}_{}-x-{}_astrocut{}".format(
                    _input_stem(file),
                    coord.ra.deg,
                    coord.dec.deg,
                    str(self._cutout_size[0]).replace(" ", ""),
                    str(self._cutout_size[1]).replace(" ", ""),
                    output_format,
                )

                # Attempt to write image to file
                cutout_path = Path(output_dir, filename).as_posix()
                success = self._save_img_to_file(img, cutout_path)
                if success:
                    cutout_paths.append(cutout_path)

        log.debug("Cutout filepaths: {}".format(cutout_paths))
        return cutout_paths

    def write_as_zip(
        self,
        output_dir: Union[str, Path] = ".",
        filename: Union[str, Path, None] = None,
        *,
        output_format: str = ".asdf",
        input_files: Optional[List[Union[str, Path, S3Path]]] = None,
        coordinates: Optional[List[Union[SkyCoord, str]]] = None,
    ) -> str:
        """
        Package the ASDF or FITS cutouts into a zip archive without writing intermediates.

        Parameters
        ----------
        output_dir : str | Path, optional
            Directory where the zip will be created. Default '.'.
        filename : str | Path | None, optional
            Name (or path) of the output zip file. If not provided, defaults to
            'astrocut_{ra}_{dec}_{size}.zip'. If provided without a '.zip' suffix,
            the suffix is added automatically.
        output_format : str, optional
            Either '.asdf' (default) or '.fits'. Determines which in-memory representation is zipped.

        Returns
        -------
        str
            Path to the created zip file.
        """
        fmt = output_format.lower().strip()
        fmt = "." + fmt if not fmt.startswith(".") else fmt
        if fmt not in (".asdf", ".fits"):
            raise InvalidInputError("File format must be either '.asdf' or '.fits'")

        if filename is None:
            filename = f"astrocut_{fmt[1:]}_cutouts.zip"

        if fmt == ".asdf":

            def iterator_factory():
                return self.iter_asdf_cutouts(input_files=input_files, coordinates=coordinates)
        else:

            def iterator_factory():
                return self.iter_fits_cutouts(input_files=input_files, coordinates=coordinates)

        def build_entries():
            for file, coord_obj, cutout_obj in iterator_factory():
                coord = coord_obj.to_string(precision=8)
                arcname = self._make_cutout_filename(file, fmt, coord=coord)
                yield arcname, cutout_obj

        with self._output_validation_context():
            return self._write_cutouts_to_zip(output_dir=output_dir, filename=filename, build_entries=build_entries)


@deprecated_renamed_argument(
    "output_file",
    None,
    "1.0.0",
    warning_type=DeprecationWarning,
    message="`output_file` is non-operational and will be removed in a future version.",
)
def asdf_cut(
    input_files: List[Union[str, Path, S3Path]],
    ra: float,
    dec: float,
    cutout_size: int = 25,
    output_file: Union[str, Path] = "example_roman_cutout.fits",
    write_file: bool = True,
    fill_value: Union[int, float] = np.nan,
    output_dir: Union[str, Path] = ".",
    output_format: str = ".asdf",
    key: str = None,
    secret: str = None,
    token: str = None,
    lite: bool = True,
    verbose: bool = False,
    *,
    allow_empty: bool = False,
    storage_options: Optional[dict] = None,
) -> Cutout2D:
    """
    Takes one of more ASDF input files (`input_files`) and generates a cutout of designated size `cutout_size`
    around the given coordinates (`coordinates`). The cutout is written to a file or returned as an object.

    This function is maintained for backwards compatibility. For maximum flexibility, we recommend using the
    ``ASDFCutout`` class directly.

    Parameters
    ----------
    input_files : str | Path | S3Path | list
        The input ASDF file(s): local paths, S3 URIs, or HTTP(S) URLs of servers that
        support ranged requests. An open binary file handle also works.
    ra : float
        The right ascension of the central cutout.
    dec : float
        The declination of the central cutout.
    cutout_size : int
        Optional, default 25. The image cutout pixel size.
        Note: Odd values for `cutout_size` generally result in a cutout that is more accurately
        centered on the target coordinates compared to even values, due to the symmetry of the
        pixel grid.
    output_file : str | Path
        Optional, default "example_roman_cutout.fits". The name of the output cutout file.
        This parameter is deprecated and will be removed in a future version.
    write_file : bool
        Optional, default True. Flag to write the cutout to a file or not.
    fill_value: int | float
        Optional, default `np.nan`. The fill value for pixels outside the original image.
    output_dir : str | Path
        Optional, default ".". The directory to write the cutout file(s) to.
    output_format : str
        Optional, default ".asdf". The format of the output cutout file. If `write_file` is False,
        then cutouts will be returned as `asdf.AsdfFile` objects if `output_format` is ".asdf" or
        as `astropy.io.fits.HDUList` objects if `output_format` is ".fits".
    key : string
        Default None. Access key ID for S3 file system. Only applicable if `input_file` is a
        cloud resource.
    secret : string
        Default None. Secret access key for S3 file system. Only applicable if `input_file` is a
        cloud resource.
    token : string
        Default None. Security token for S3 file system. Only applicable if `input_file` is a
        cloud resource.
    lite : bool
        Optional, default True. If True, the cutout will be created in "lite" mode,
        which means that it will only contain the data and an updated world coordinate system.
        If False, cutouts will be made from all arrays in the input file (e.g., data, error,
        uncertainty, variance, etc.) where the last two dimensions match the shape of the science data array.
        It also preserves all of the metadata from the input file.
    verbose : bool
        Default False. If True, intermediate information is printed.
    allow_empty : bool
        Optional, default False. If True, retain cutouts whose pixels are all zero and/or NaN,
        marking them with ``empty=True`` in their ASDF metadata (``EMPTY=True`` in FITS output).
        Non-overlapping requests are still rejected.
    storage_options : dict
        Default None. Extra fsspec options for opening remote files, e.g.
        ``{"headers": {"Authorization": "token <MAST token>"}}`` for an HTTP(S) URL.

    Returns
    -------
    response : str | list
        A list of cutout file paths if `write_file` is True, otherwise a list of cutout objects.
    """
    asdf_cutout = ASDFCutout(
        input_files,
        f"{ra} {dec}",
        cutout_size,
        fill_value,
        key=key,
        secret=secret,
        token=token,
        lite=lite,
        verbose=verbose,
        allow_empty=allow_empty,
        storage_options=storage_options,
    )

    if not write_file:  # Returns as Cutout2D objects
        return asdf_cutout.cutouts

    # Get output format in standard form
    output_format = f".{output_format}" if not output_format.startswith(".") else output_format
    output_format = output_format.lower()

    if output_format == ".asdf":
        return asdf_cutout.write_as_asdf(output_dir)
    elif output_format == ".fits":
        return asdf_cutout.write_as_fits(output_dir)
    else:
        # Error if output format not recognized
        raise InvalidInputError(
            f'Output format {output_format} is not recognized. Valid options are ".asdf" and ".fits".'
        )


def _copy_gwcs_for_slicing(gwcsobj: gwcs.wcs.WCS) -> gwcs.wcs.WCS:
    """
    Return a copy of ``gwcsobj`` that `ASDFCutout._slice_gwcs` can change freely.

    Slicing inserts a shift after the detector frame and sets a bounding box. gwcs makes
    both changes to the steps of the WCS pipeline in place, and replaces the models in
    those steps rather than changing them. A copy of the WCS object with its own copies
    of the steps is therefore enough. It shares the models and frames with the original,
    and costs microseconds, where a deep copy of a Roman GWCS costs about 15 ms per cutout.
    A GWCS whose internals look different gets a deep copy.
    """
    pipeline = getattr(gwcsobj, "_pipeline", None)
    if isinstance(pipeline, list):
        try:
            tmp = copy(gwcsobj)
            tmp._pipeline = [copy(step) for step in pipeline]
            tmp._approx_inverse = None  # bound to the original; gwcs recomputes it when needed
            return tmp
        except Exception:  # noqa: BLE001 - fall back to the safe copy
            pass
    return deepcopy(gwcsobj)


def _detector_limits(gwcsobj: gwcs.wcs.WCS) -> Optional[Tuple[Tuple[float, float], ...]]:
    """Return the GWCS bounding box as ``((xmin, xmax), (ymin, ymax))``, or None."""
    try:
        bounding_box = gwcsobj.bounding_box
        if bounding_box is None:
            return None
        intervals = bounding_box.bounding_box(order="F")
        limits = tuple((float(low), float(high)) for low, high in intervals)
    except Exception:  # noqa: BLE001 - an unusual GWCS just gets the default treatment
        return None
    return limits if len(limits) == 2 else None


def _tangent_plane_offsets(lon, lat, lon0: float, lat0: float):
    """Gnomonic (TAN) standard coordinates of ``(lon, lat)`` about ``(lon0, lat0)``, in degrees."""
    ra = np.radians(lon)
    dec = np.radians(lat)
    ra0 = np.radians(lon0)
    dec0 = np.radians(lat0)
    delta = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(delta)
    xi = np.cos(dec) * np.sin(delta) / cos_c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(delta)) / cos_c
    return np.degrees(xi), np.degrees(eta)


def _evaluate_gwcs(gwcsobj: gwcs.wcs.WCS, xs: np.ndarray, ys: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Evaluate the GWCS forward transform at pixel positions, ignoring its bounding box.

    Returns ``(lon, lat)`` as float arrays, or None if the transform raises. A call costs
    about the same for one point as for a dozen, since nearly all of it is the overhead
    of walking the transform pipeline, so callers batch their points into one call.
    """
    try:
        lon, lat = gwcsobj(xs, ys, with_bounding_box=False)
    except Exception:  # noqa: BLE001 - an unusual GWCS just gets the fitted approximation
        return None
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def _linearization_stencil(pixel_coords: Tuple[float, float], step: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """The five pixels a local linearization samples: the center, then +-x, then +-y."""
    x0, y0 = pixel_coords
    return np.array([x0, x0 + step, x0 - step, x0, x0]), np.array([y0, y0, y0, y0 + step, y0 - step])


def _cutout_corners(pixel_coords: Tuple[float, float], extent: float) -> Tuple[np.ndarray, np.ndarray]:
    """The four corners of a square of side ``extent`` pixels centered on ``pixel_coords``."""
    x0, y0 = pixel_coords
    half = extent / 2
    xs = np.array([x0 - half, x0 + half, x0 - half, x0 + half])
    ys = np.array([y0 - half, y0 - half, y0 + half, y0 + half])
    return xs, ys


def _local_linear_wcs(
    gwcsobj: gwcs.wcs.WCS,
    pixel_coords: Tuple[float, float],
    stencil_sky: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[WCS]:
    """
    Build a plain TAN WCS tangent to the GWCS at ``pixel_coords``, or None.

    This is the linearization of the GWCS at the cutout position: five evaluations of
    the forward transform, versus the polynomial fit over a sampling grid that
    `~gwcs.wcs.WCS.to_fits_sip` performs. It is only valid near ``pixel_coords``, so
    the caller must check it against the GWCS over the cutout footprint before using it.

    ``stencil_sky`` may carry the GWCS already evaluated at `_linearization_stencil`,
    so that a caller can batch those evaluations with others.
    """
    x0, y0 = pixel_coords
    step = 1.0
    if stencil_sky is None:
        stencil_sky = _evaluate_gwcs(gwcsobj, *_linearization_stencil(pixel_coords, step))
        if stencil_sky is None:
            return None
    lon, lat = stencil_sky
    if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
        return None

    lon0, lat0 = float(lon[0]), float(lat[0])
    xi, eta = _tangent_plane_offsets(lon, lat, lon0, lat0)
    cd = np.array(
        [
            [(xi[1] - xi[2]) / (2 * step), (xi[3] - xi[4]) / (2 * step)],
            [(eta[1] - eta[2]) / (2 * step), (eta[3] - eta[4]) / (2 * step)],
        ]
    )
    if not np.all(np.isfinite(cd)) or abs(np.linalg.det(cd)) == 0:
        return None

    wcs_local = WCS(naxis=2)
    wcs_local.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs_local.wcs.cunit = ["deg", "deg"]
    wcs_local.wcs.crpix = [x0 + 1.0, y0 + 1.0]
    wcs_local.wcs.crval = [lon0, lat0]
    wcs_local.wcs.cd = cd
    return wcs_local


def _linear_wcs_error_pixels(
    gwcsobj: gwcs.wcs.WCS,
    wcs_local: WCS,
    pixel_coords: Tuple[float, float],
    extent: float,
    corner_sky: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[float]:
    """
    Largest disagreement between ``wcs_local`` and the GWCS over the cutout, in pixels.

    ``corner_sky`` may carry the GWCS already evaluated at `_cutout_corners`.
    """
    xs, ys = _cutout_corners(pixel_coords, extent)
    if corner_sky is None:
        corner_sky = _evaluate_gwcs(gwcsobj, xs, ys)
        if corner_sky is None:
            return None
    lon, lat = corner_sky
    try:
        approx_lon, approx_lat = wcs_local.all_pix2world(xs, ys, 0)
    except Exception:  # noqa: BLE001
        return None
    if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(approx_lon))):
        return None

    separation = np.hypot(
        (approx_lon - lon) * np.cos(np.radians(lat)),
        approx_lat - lat,
    )
    scale = np.sqrt(abs(np.linalg.det(wcs_local.wcs.cd)))
    if scale <= 0:
        return None
    return float(np.max(separation) / scale)


def _cutout_extent_pixels(wcs_local: Optional[WCS], cutout_size) -> Optional[float]:
    """Return the largest cutout dimension in pixels, or None if it cannot be determined."""
    extents = []
    scale = None
    for dim in np.atleast_1d(cutout_size):
        if isinstance(dim, Quantity):
            if dim.unit == u.pix:
                extents.append(abs(float(dim.value)))
            elif dim.unit.physical_type == "angle":
                if scale is None:
                    if wcs_local is None:
                        return None
                    scale = float(np.sqrt(abs(np.linalg.det(wcs_local.wcs.cd))))
                    if scale <= 0:
                        return None
                extents.append(abs(float(dim.to_value(u.deg))) / scale)
            else:
                return None
        else:
            extents.append(abs(float(dim)))
    if not extents:
        return None
    largest = max(extents)
    return largest if np.isfinite(largest) else None


def _local_bounding_box(
    gwcsobj: gwcs.wcs.WCS,
    pixel_coords: Tuple[float, float],
    extent: Optional[float],
    margin: float = 16.0,
    min_half_width: float = 64.0,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    Return a bounding box around ``pixel_coords`` that covers the cutout, or None.

    Fitting a FITS approximation to the whole detector costs the same whether the
    cutout is 25 pixels or 2000; restricting the fit to the neighborhood the cutout
    actually occupies is both cheaper and more accurate there. Returns None -- meaning
    "fit the whole detector" -- when the cutout size cannot be resolved to pixels or
    when the neighborhood is not usefully smaller than the detector.
    """
    x, y = pixel_coords
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    if extent is None:
        return None

    half_width = max(extent / 2 + margin, min_half_width)
    box = [(x - half_width, x + half_width), (y - half_width, y + half_width)]

    limits = _detector_limits(gwcsobj)
    if limits is not None:
        box = [(max(low, limit[0]), min(high, limit[1])) for (low, high), limit in zip(box, limits)]
        if any(high - low < 2 * min_half_width for low, high in box):
            return None  # the cutout is comparable to the detector; fit it all
        if all(low <= limit[0] and high >= limit[1] for (low, high), limit in zip(box, limits)):
            return None

    return (box[0], box[1])


def _center_pixels(gwcsobj: gwcs.wcs.WCS, ras, decs) -> List[Tuple[float, float]]:
    """
    Return the (x, y) pixel position of each sky position, from one call to the GWCS inverse.

    A call costs about the same for one position as for many, so the positions of all the
    coordinates on a file go through the GWCS together. See `get_center_pixel`.
    """
    xs, ys = gwcsobj.invert(np.asarray(ras, dtype=float), np.asarray(decs, dtype=float), with_bounding_box=False)
    xs = np.atleast_1d(xs.value if isinstance(xs, Quantity) else xs)
    ys = np.atleast_1d(ys.value if isinstance(ys, Quantity) else ys)
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def get_center_pixel(gwcsobj: gwcs.wcs.WCS, ra: float, dec: float) -> Tuple[int, int]:
    """
    Get the closest pixel location on an input image for a given set of coordinates.

    Parameters
    ----------
    gwcsobj : gwcs.wcs.WCS
        The GWCS object.
    ra : float
        The right ascension of the input coordinates.
    dec : float
        The declination of the input coordinates.

    Returns
    -------
    pixel_coords : tuple
        The (row, col) pixel coordinates of the input coordinates on the image.
    """
    # Map the coordinates to a pixel's location on the 2d image
    row, col = gwcsobj.invert(np.atleast_1d(ra), np.atleast_1d(dec), with_bounding_box=False)
    row_pix = float(row.value[0]) if isinstance(row, Quantity) else float(row[0])
    col_pix = float(col.value[0]) if isinstance(col, Quantity) else float(col[0])
    pixel_coords = (row_pix, col_pix)

    return pixel_coords
