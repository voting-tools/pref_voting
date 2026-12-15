Installation
============

``pref_voting`` requires Python 3.10 or later. The standard installation uses
NumPy and SciPy and does not require Numba or llvmlite.

Install from PyPI
-----------------

To install the latest release with pip, run

.. code-block:: shell

    pip3 install pref_voting

If you use `uv <https://docs.astral.sh/uv/>`_, run

.. code-block:: shell

    uv pip install pref_voting

Both pip and uv automatically install
``filelock``, ``matplotlib``, ``nashpy``, ``networkx``, ``numpy``, ``ortools``,
``pathos``, ``preflibtools``, ``prefsampling``, ``random2``, ``scipy``, ``seaborn``,
``tabulate``, and ``tqdm``.

Install from source
-------------------

To install the development version, clone the repository and run pip
from the repository root.

.. code-block:: shell

    git clone https://github.com/voting-tools/pref_voting
    cd pref_voting
    pip3 install .

Optional dependencies
---------------------

The :doc:`optional interfaces <interfaces>` let you convert profiles between
``pref_voting`` and `VoteKit <https://votekit.readthedocs.io>`_ or
`abcvoting <https://abcvoting.readthedocs.io>`_. Choose one of the following
commands.

.. code-block:: shell

    pip3 install "pref_voting[votekit]"      # VoteKit
    pip3 install "pref_voting[abcvoting]"    # abcvoting
    pip3 install "pref_voting[interfaces]"   # Both interfaces

The ``votekit`` and ``interfaces`` extras install VoteKit only on Python 3.11,
3.12, and 3.13. On other Python versions, the installer skips VoteKit even
if you request it. Installing VoteKit can also install Numba and llvmlite.
