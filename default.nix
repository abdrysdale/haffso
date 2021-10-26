{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/4c87cb87a2db6b9eb43541c1cf83f2a2f725fa25.tar.gz") {} }:

pkgs.buildEnv {

  name = "my-tools";
  paths = [

    # Build tools
    pkgs.python38Packages.poetry
    pkgs.python38Packages.pandas
    pkgs.python38Packages.pytest
    pkgs.python38Packages.scipy
    pkgs.python38Packages.tkinter

    # Dev tools
    pkgs.vim
    pkgs.git
  ];
}
