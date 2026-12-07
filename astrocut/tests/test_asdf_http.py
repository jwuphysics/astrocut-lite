"""ASDF cutouts from files served over HTTP(S), and from open file handles."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import asdf
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

from astrocut.asdf_cutout import ASDFCutout, _is_cloud_file, asdf_cut
from astrocut.exceptions import DataWarning, InvalidQueryError
from astrocut.tests.test_asdf_cutout import make_fake
from astrocut.utils.utils import _input_filename, _input_name, _input_stem, _redact_url

pytest.importorskip("fsspec")
pytest.importorskip("aiohttp")
pytest.importorskip("lz4")

TOKEN = "secret-test-token"


class _RangeServer(ThreadingHTTPServer):
    """Serves files by ``?product_name=``, like MAST's retrieve endpoint: ranged GETs only, no HEAD."""

    daemon_threads = True

    def __init__(self, files):
        super().__init__(("127.0.0.1", 0), _RangeHandler)
        self.files = files  # name -> bytes
        self.requests = []  # (method, range header, authorized, bytes sent)
        self.lock = threading.Lock()
        self.throttle = 0  # answer this many GETs with 429 before serving any
        self.fail_large_ranges = False  # answer ranged reads over 2 MB (the data chunks) with 500
        self.forbid_large_ranges = 0  # answer this many of those reads with 403, like an expired signed link


class _RangeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _record(self, rng, sent):
        with self.server.lock:
            authorized = self.headers.get("Authorization") == f"token {TOKEN}"
            self.server.requests.append((self.command, rng, authorized, sent))

    def do_HEAD(self):  # noqa: N802 - MAST answers HEAD with 405
        self._record(None, 0)
        self.send_response(405)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        if self.headers.get("Authorization") != f"token {TOKEN}":
            self._record(None, 0)
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        name = parse_qs(urlsplit(self.path).query).get("product_name", [""])[0]
        data = self.server.files.get(name)
        if data is None:
            self._record(None, 0)
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        with self.server.lock:
            throttled = self.server.throttle > 0
            self.server.throttle -= throttled
        if throttled:
            self._record("429", 0)
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if rng and rng.startswith("bytes="):
            start_s, _, end_s = rng[len("bytes=") :].partition("-")
            start = int(start_s)
            end = min(int(end_s) if end_s else len(data) - 1, len(data) - 1)
            if end - start > 2_000_000:
                with self.server.lock:
                    forbidden = self.server.forbid_large_ranges > 0
                    self.server.forbid_large_ranges -= forbidden
                if forbidden:
                    self._record("403", 0)
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if self.server.fail_large_ranges and end - start > 2_000_000:
                self._record("500", 0)
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        self._record(rng, len(body))


@pytest.fixture
def lz4_image(tmp_path):
    """A large-ish lz4-compressed Roman-like ASDF file, so that a cutout reads only part of it."""
    data, wcsobj = make_fake(2000, 2000, 30.0, 45.0)
    # A plain array, as in Roman files: a Quantity is stored under a unit tag and always loads in full.
    data = np.asarray(getattr(data, "value", data), dtype=np.float32)
    tree = {"roman": {"meta": {"wcs": wcsobj, "product_type": "l3"}, "data": data}}
    path = tmp_path / "r_test_coadd.asdf"
    asdf.AsdfFile(tree).write_to(path, all_array_compression="lz4")
    return path


@pytest.fixture
def server(lz4_image):
    srv = _RangeServer({lz4_image.name: lz4_image.read_bytes()})
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _url(server, name, extra=""):
    host, port = server.server_address
    return f"http://{host}:{port}/api/retrieve_product?product_name={name}{extra}"


AUTH = {"headers": {"Authorization": f"token {TOKEN}"}}
CENTER = SkyCoord("29.99901792 44.99930555", unit="deg")


def test_http_urls_are_remote():
    assert _is_cloud_file("https://example.org/a.asdf")
    assert _is_cloud_file("HTTP://example.org/a.asdf")
    assert _is_cloud_file("s3://bucket/a.asdf")
    assert not _is_cloud_file("/data/https_a.asdf")


def test_input_names_from_urls():
    url = "https://mast.example/api/retrieve_product?product_name=r01084_x_coadd.asdf"
    assert _input_filename(url) == "r01084_x_coadd.asdf"
    assert _input_stem(url) == "r01084_x_coadd"
    assert _input_stem("https://host/dir/file_cal.asdf?versionId=3") == "file_cal"
    assert _input_stem("s3://bucket/key/file_cal.asdf") == "file_cal"
    assert _input_stem("/local/dir/file_cal.asdf") == "file_cal"
    # credentials in a query string never reach a header
    signed = "https://host/f.asdf?X-Amz-Signature=abc&X-Amz-Credential=def&token=ghi&versionId=3"
    name = _redact_url(_input_name(signed))
    assert "abc" not in name and "def" not in name and "ghi" not in name
    assert "versionId=3" in name
    # a credential that looks like a file name is never used to name a cutout
    assert _input_filename("https://host/dl?product_name=x_cal.asdf&token=abc.def") == "x_cal.asdf"
    assert _input_filename("https://host/dl?token=abc.def") == "dl"


def test_http_cutout_records_redacted_url(server, lz4_image, tmp_path):
    """Cutouts are filed under the URL as given, but written records and file names hide its credentials."""
    url = _url(server, lz4_image.name, "&X-Amz-Signature=sig-SECRET&token=tok-SECRET.x")
    cutout = ASDFCutout(url, CENTER, 25, storage_options=AUTH)
    assert list(cutout.cutouts_by_file) == [url]
    (fits_path,) = cutout.write_as_fits(tmp_path)
    (asdf_path,) = cutout.write_as_asdf(tmp_path)
    assert "SECRET" not in fits_path and "SECRET" not in asdf_path
    with fits.open(fits_path) as hdul:
        assert "SECRET" not in hdul["CUTOUT"].header["ORIG_FLE"]
        assert "REDACTED" in hdul["CUTOUT"].header["ORIG_FLE"]
    with asdf.open(asdf_path) as af:
        assert "SECRET" not in af["roman"]["meta"]["orig_file"]


def test_http_cutout_matches_local(server, lz4_image, tmp_path):
    """A cutout over HTTP equals the local one, reads a fraction of the file, and sends the headers."""
    local = ASDFCutout(lz4_image, CENTER, 25).cutouts["cutout"][0]

    url = _url(server, lz4_image.name)
    remote = ASDFCutout(url, CENTER, 25, storage_options=AUTH)
    np.testing.assert_array_equal(remote.cutouts["cutout"][0].data, local.data)

    gets = [r for r in server.requests if r[0] == "GET"]
    assert gets and all(authorized for _, _, authorized, _ in gets)
    assert all(rng is not None for _, rng, _, _ in gets), "every GET should be a ranged read"
    sent = sum(r[3] for r in gets)
    assert sent < lz4_image.stat().st_size / 2, f"read {sent} of {lz4_image.stat().st_size} bytes"
    assert not any(r[0] == "HEAD" for r in server.requests), "size should come from a ranged GET, not HEAD"

    # Output names come from the product name in the query string, and the headers never land in the file
    (path,) = remote.write_as_fits(tmp_path)
    assert path.split("/")[-1].startswith("r_test_coadd_")
    with fits.open(path) as hdul:
        assert hdul["CUTOUT"].header["ORIG_FLE"] == url
        assert TOKEN not in repr(hdul[0].header) + repr(hdul["CUTOUT"].header)


def test_http_cutout_asdf_cut(server, lz4_image, tmp_path):
    url = _url(server, lz4_image.name)
    (path,) = asdf_cut(
        url,
        CENTER.ra.deg,
        CENTER.dec.deg,
        cutout_size=11,
        output_dir=tmp_path,
        output_format=".asdf",
        storage_options=AUTH,
    )
    assert path.split("/")[-1].startswith("r_test_coadd_")
    with asdf.open(path) as af:
        assert af["roman"]["data"].shape == (11, 11)
        assert af["roman"]["meta"]["orig_file"] == url


def test_http_cutout_several_files_concurrently(server, lz4_image):
    """Two or more URLs are read concurrently, like S3 files."""
    urls = [_url(server, lz4_image.name, f"&copy={i}") for i in range(3)]
    cutout = ASDFCutout(urls, CENTER, 15, storage_options=AUTH)
    assert cutout._concurrent_reads(urls) == 3
    assert len(cutout.cutouts) == 3
    first = cutout.cutouts["cutout"][0]
    for c in cutout.cutouts["cutout"][1:]:
        np.testing.assert_array_equal(c.data, first.data)


def test_http_cutout_without_credentials_fails(server, lz4_image):
    with pytest.raises(Exception):
        ASDFCutout(_url(server, lz4_image.name), CENTER, 25)


def test_http_rate_limited_requests_are_retried(server, lz4_image):
    """Requests answered with 429 are retried, and the cutout still comes out right."""
    local = ASDFCutout(lz4_image, CENTER, 25).cutouts["cutout"][0]
    server.throttle = 3
    remote = ASDFCutout(_url(server, lz4_image.name), CENTER, 25, storage_options=AUTH)
    np.testing.assert_array_equal(remote.cutouts["cutout"][0].data, local.data)
    assert sum(1 for r in server.requests if r[1] == "429") == 3


@pytest.mark.parametrize("size", [25, 600])  # one chunk (a single read), several chunks (a batch)
def test_http_failed_chunk_read_does_not_fetch_whole_file(server, lz4_image, size):
    """If the data chunks cannot be read, the file is skipped with a warning, not downloaded in full."""
    server.fail_large_ranges = True
    with pytest.warns(DataWarning, match="Could not read the cutout rows"):
        with pytest.raises(InvalidQueryError):
            ASDFCutout(_url(server, lz4_image.name), CENTER, size, storage_options=AUTH)
    sent = sum(r[3] for r in server.requests)
    assert sent < lz4_image.stat().st_size / 4, f"served {sent} of {lz4_image.stat().st_size} bytes"


def test_http_transient_forbidden_chunk_reads_are_retried(server, lz4_image):
    """A 403 on a chunk read (as from an expired signed redirect) is retried from the original URL."""
    local = ASDFCutout(lz4_image, CENTER, 600).cutouts["cutout"][0]
    server.forbid_large_ranges = 4  # the batch, then each chunk's first retry on its own
    remote = ASDFCutout(_url(server, lz4_image.name), CENTER, 600, storage_options=AUTH)
    np.testing.assert_array_equal(remote.cutouts["cutout"][0].data, local.data)
    assert sum(1 for r in server.requests if r[1] == "403") == 4


def test_http_failure_warning_hides_url_credentials(server, lz4_image):
    """Error text quoting a URL never repeats the credentials in its query string."""
    server.fail_large_ranges = True
    url = _url(server, lz4_image.name, "&X-Amz-Signature=sig-SECRET&token=tok-SECRET")
    with pytest.warns(DataWarning) as record:
        with pytest.raises(InvalidQueryError):
            ASDFCutout(url, CENTER, 25, storage_options=AUTH)
    text = " ".join(str(w.message) for w in record)
    assert "Could not read the cutout rows" in text
    assert "SECRET" not in text
