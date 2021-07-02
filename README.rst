========================
1D Haemodynamic Solver
========================

------------
Introduction
------------

This project is the Python implementation of the 1D haemodynamic solver using the `Enhanced Trapezium Method <https://onlinelibrary.wiley.com/doi/abs/10.1002/cnm.2837>`_ proposed by Carson and Van Loon.

This project exists to provide a fast and efficient 1D haemodynamic solver to solve for network flows.

For now, the project is only applied to a simple 5 vessel vascular network and the ADAN56, however it will shortly be applied to a closed loop model.

------------
Installation
------------

Clone this repository::

    git clone git@gitlab.com:abdrysdale/ffr-cfd.git

Follow the next set of instructions to enter the development environment.

^^^^^^^^^^^
Recommended
^^^^^^^^^^^

Use `nix <https://github.com/NixOS/nix>`_ and `poetry <https://github.com/python-poetry/poetry>`_.


* Install nix by following installation instructions for your particular distribution/operating system.
* Run ``nix-shell`` in the cloned directory.
* For the first time only, run ``poetry install`` to install all project dependencies.

This is the development environment, enjoy!

^^^^^^^^^^^^^^^^^^^^^^^^^
Slightly Less Recommended
^^^^^^^^^^^^^^^^^^^^^^^^^

Use poetry only.

* Install poetry in the recommended way for your distribution/operating system.
* Run ``poetry update; poetry install; poetry shell`` to ensure the dependencies are up to date and to enter the shell.

You're now in the development environment but as you didn't use nix I can't guarantee that your system is the same as mine.


^^^^^^^^^^^^^^^^^^^^^
Even Less Recommended
^^^^^^^^^^^^^^^^^^^^^

Using pip.

* Ensure pip is installed on your system.
* Try ``pip install -r requirements.txt`` and hope everything works.

-----
Usage
-----

----------
Contribute
----------

See '<CONTRIBUTING.md>'_ for information on how to contribute.

-------
Support
-------

* Contact `Alex Drysdale <mailto:2026353@swansea.ac.uk>`_

-------
Licence
-------

This project is licensed under the GNU-GPL version 3 license.
