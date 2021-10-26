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

        docker build -t al/alpine-nix .

* Check that the image has been built::

	docker image ls

Under the `REPOSITORY` there should be an image named `al/alphine-nix`.

* Enter an interactive shell within the docker container mounting the current directory to the `/app` directory within the container::

	docker run -it -v "$(pwd)":/app al/alpine-nix sh

* From within the docker image, change to the `/app` directory and set up the nix-shell with::

	nix-shell

* The poetry shell should have already been spawned. You should then install the poetry dependencies with::

    poetry install

For more information about `nix <https://nixos.wiki/wiki/Nix_Expression_Language>`_ or `poetry <https://python-poetry.org/>`_ see their official documentation.

--------------------------
Installation (Singularity)
--------------------------

* Following the `official documentation <https://singularity.hpcng.org/user-docs/master/quick_start.html>`_, install singularity.

* Clone this repository and change directory into the repository::

        git clone https://gitlab.com/abdrysdale/ffr-cfd.git

* Build the singularity container with::

        singularity build --sandbox --fix-perms centos-nix.sif centos-nix.def

* Enter an interactive shell within the singularity container mounting the current directory to the `/app` directory within the container::

        singularity shell -w --bind "$(pwd)":/app centos-nix.sif

* From within the singularity container, change to the `/app` directory and spawn the poetry shell with::

        poetry shell

* You should then install the poetry dependencies with::

        poetry install

For more information about `nix <https://nixos.wiki/wiki/Nix_Expression_Language>`_ or `poetry <https://python-poetry.org/>`_ see their official documentation.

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
