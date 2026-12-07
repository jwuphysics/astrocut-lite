astrocut-lite
=============

astrocut-lite is a fork of `astrocut <https://github.com/spacetelescope/astrocut>`_, the cutout package
written for the MAST archive at STScI. It makes cutouts of Nancy Grace Roman Space Telescope images in ASDF
files faster. The biggest gains are for files on Amazon S3 or on the MAST download service.

astrocut-lite starts from astrocut 1.5.1 and keeps its API. Nearly all of the changes are in ``ASDFCutout``
and ``asdf_cut``. FITS, TESS and other cutouts work the same as in astrocut, so the
`astrocut documentation <https://astrocut.readthedocs.io>`_ applies here too.


Installation
------------

.. code-block:: bash

    pip install "astrocut[all] @ git+https://github.com/jwuphysics/astrocut-lite.git"

The package is still imported as ``astrocut``, so install it in place of astrocut, not next to it. The
``[all]`` extra adds ``stdatamodels``, which astrocut uses to embed the GWCS in FITS cutouts.

For a script that you run with ``uv run``, list it at the top of the script:

.. code-block:: python

    # /// script
    # requires-python = ">=3.11"
    # dependencies = [
    #     "astrocut[all] @ git+https://github.com/jwuphysics/astrocut-lite.git",
    # ]
    # ///


Examples
--------

A cutout from a simulated Roman exposure in the public MAST bucket on S3:

.. code-block:: python

    from astrocut import ASDFCutout

    url = "s3://stpubdata/roman/nexus/soc_simulations/r00340/l2/r0034001001001001001_0001_wfi01_f062_cal.asdf"
    cutout = ASDFCutout(url, "267.5547 -29.8498", cutout_size=100)
    cutout.write_as_fits()

A cutout from a file on the MAST download service. Pass your MAST token in ``storage_options``:

.. code-block:: python

    url = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name=<file>_coadd.asdf"
    cutout = ASDFCutout(
        url,
        "<ra> <dec>",
        cutout_size=251,
        storage_options={"headers": {"Authorization": f"token {mast_token}"}},
    )

As in astrocut, you can pass a list of files and a list of coordinates.


What is different from astrocut
-------------------------------

Faster cutouts
^^^^^^^^^^^^^^

- ``ASDFCutout`` decompresses only the parts of a Roman science array that hold the cutout. The 4088 by 4088
  science array of a Roman WFI exposure is stored as 16 lz4-compressed chunks, and a 100 pixel cutout needs 2
  of them. When several coordinates fall on one file, each chunk is decompressed once.
- ``ASDFCutout`` does not check input files or cutouts against their ASDF schemas. The check on writing took
  most of the time to write a cutout. With asdf 4 and 5, the check on reading took more than half the time to
  open a Roman file.
- The FITS WCS of each cutout is built from the GWCS at that cutout, instead of fitted over the whole detector.
  See below for how this changes the FITS headers.
- The GWCS of each cutout is made from a light copy of the input GWCS. astrocut makes a deep copy, which takes
  about 16 ms for every cutout.

These times are for lite 100 pixel cutouts of Roman L2 exposures on local disk, each written as ASDF and as
FITS, on an Apple M3 laptop:

=========================================================  ==============  =============
Cutouts                                                    astrocut 1.5.1  astrocut-lite
=========================================================  ==============  =============
Three cutouts, one from each of three exposures            0.72 s          0.21 s
Twenty cutouts from one exposure                           2.4 s           0.73 s
=========================================================  ==============  =============

Files on S3 and on MAST
^^^^^^^^^^^^^^^^^^^^^^^

- Remote files are read with a 1 MB read-ahead, instead of the s3fs default of 50 MiB. The start and the end of
  each file are fetched once, together. A lite cutout of a 205 MB Roman exposure on S3 fetches about 9 MB.
  With astrocut, the same cutout fetches more than half of the file.
- A lite cutout of two or more remote files reads up to eight of the files at the same time.
- ``ASDFCutout`` and ``asdf_cut`` accept ``http://`` and ``https://`` URLs of servers that support ranged
  requests, such as the MAST download service. The new ``storage_options`` argument passes options to fsspec,
  e.g. an authorization header. These options are never written into a cutout. When a URL is written to
  ``ORIG_FLE`` or ``orig_file``, the values of query parameters that look like credentials are removed.
- Requests that get HTTP 429 or 502 to 504 are retried. If a read of the cutout rows keeps failing, the file is
  skipped with a warning rather than read in full.

From a home internet connection, three lite cutouts from three Roman exposures on S3 take about 2.4 s. One
request over four exposures on S3 takes about 2.2 s.

Smaller changes
^^^^^^^^^^^^^^^

- An open file handle passed as ``input_files`` is treated as one input file. astrocut reads it line by line
  and fails.
- ``import astrocut`` no longer imports ``scipy.interpolate``, which only moving target cutouts use.
- ``lz4`` is a dependency, because Roman files are lz4 compressed.


Things to know
--------------

- Schema validation is off by default. To turn it back on, set ``ASDFCutout.validate_on_read = True`` and
  ``ASDFCutout.validate_output = True``, or pass ``validate_output=True`` to ``write_as_asdf``. While a cutout
  is written without validation, an asdf write in another thread of the same process also skips validation.
- The FITS WCS keywords are not the same as in astrocut. Cutouts up to about 250 pixels on a side get a TAN WCS
  with a CD matrix and no SIP terms. This WCS agrees with the GWCS to within 0.05 pixel over the cutout. Larger
  cutouts get SIP polynomials fitted over the cutout. On the Roman exposures we tested, the FITS WCS agrees
  with the GWCS to within 1.3 mas, and a Roman pixel is 110 mas.
- The cutout pixels, and the GWCS in ASDF cutouts, are the same as in astrocut.
- When the cutout size is an angle, it is converted to pixels with the pixel scale at the cutout. Near a
  detector edge, such a cutout can be a pixel or two larger or smaller than in astrocut.


Development
-----------

.. code-block:: bash

    git clone https://github.com/jwuphysics/astrocut-lite.git
    cd astrocut-lite
    pip install -e ".[test,all]"
    pytest astrocut/tests

astrocut-lite uses `ruff <https://github.com/astral-sh/ruff>`_ to check style:

.. code-block:: bash

    ruff check .
    ruff format --check .


License
-------

This project is Copyright (c) MAST Archive Developers and licensed under
the terms of the BSD 3-Clause license. This package is based upon
the `Astropy package template <https://github.com/astropy/package-template>`_
which is licensed under the BSD 3-clause license. See the licenses folder for
more information.
