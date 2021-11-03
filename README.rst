========================
1D Haemodynamic Solver
========================

------------
Introduction
------------

This project is the Python implementation of the 1D haemodynamic solver using the `Enhanced Trapezium Method <https://onlinelibrary.wiley.com/doi/abs/10.1002/cnm.2837>`_ proposed by Carson and Van Loon.

This project exists to provide a fast and efficient 1D haemodynamic solver to solve for network flows.

For now, the project is only applied to a simple 5 vessel vascular network and the ADAN56, however it will shortly be applied to a closed loop model.

---------------------
Installation (Docker)
---------------------

* Following the `official documentation <https://docs.docker.com/get-docker/>`_, install docker.

* Clone this repository and change directory into the repository::

        git clone https://gitlab.com/abdrysdale/ffr-cfd.git

* Build the docker image::

        docker build -t CONTAINER_NAME .

* Check that the image has been built::

        docker image ls

Under the `REPOSITORY` there should be an image named `CONTAINER_NAME`.

* Enter an interactive shell within the docker container mounting the current directory to the `/app` directory within the container::

        docker run -it -v "$(pwd)":/app CONTAINER_NAME sh

For more information about `nix <https://nixos.wiki/wiki/Nix_Expression_Language>`_ or `poetry <https://python-poetry.org/>`_ see their official documentation.

--------------------------
Installation (Singularity)
--------------------------

* Follow the steps to build the docker image as described in the section above.

* Following the `official documentation <https://singularity.hpcng.org/user-docs/master/quick_start.html>`_, install singularity.
For more information about `nix <https://nixos.wiki/wiki/Nix_Expression_Language>`_ or `poetry <https://python-poetry.org/>`_ see their official documentation.

* Build the singularity container from the docker image with::

        singularity build python.sif docker-daemon://CONTAINER_NAME:latest


* Enter an interactive container with::

        singularity shell --bind "$(pwd)":/app python.sif

-----
Usage
-----

----------
Contribute
----------

See `<CONTRIBUTING.md>`_ for information on how to contribute.

-------
Support
-------

* Contact `Alex Drysdale <mailto:2026353@swansea.ac.uk>`_

-------
Licence
-------

This project is licensed under the GNU-GPL version 3 license.
